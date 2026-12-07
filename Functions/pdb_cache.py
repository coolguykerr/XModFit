"""
pdb_cache.py -- shared, input-keyed caches for the XLayersPDB* model family.

Every XLayersPDB* variant (XLayersPDB, XLayersPDB_G/_H/_box, and any future
XLayersPDB_<name>) reads the same PDB file and builds the same atom table before
running its own (per-variant) electron-density physics.  Historically each variant
carried its OWN ``pdbread`` as an ``@lru_cache``-decorated METHOD, so the cache was
keyed on ``self`` (object identity) with ``maxsize=2``.  Consequences:

  * two model instances -- e.g. two datasets, or a model and its ``deepcopy`` in the
    joint-fit path -- never shared a cached read even for the SAME .pdb file;
  * with more than two live PDB-model instances the tiny cache thrashed and every
    dataset switch re-parsed the structure (Bio.PDB) AND re-fetched the mendeleev
    element table.

This module lives in ``Functions/`` (NOT inside a category folder like
``Functions/XRR/``) on purpose: XModFit treats every ``.py`` in a category folder
as a fittable model class named after the file, so a helper module there would be
mis-listed as a function and break the function list.

This module lifts the byte-identical, ``self``-independent parts out to module-level
functions keyed on their real inputs, so the read is shared across instances,
``deepcopy``s, datasets and variants, and fetched from mendeleev only once per
process.  The per-variant physics (``ED_profrot`` / ``calcProfComb`` and their
bespoke kernels) stays in each model file -- only the common PDB scaffolding lives
here.
"""

import io
import warnings
from functools import lru_cache

import numpy as np
import Bio.PDB
from Bio.PDB.PDBExceptions import PDBConstructionException
from Bio.PDB.StructureBuilder import StructureBuilder

# Residue names treated as water (compared on the stripped name, PDB columns 18-21,
# so the 4-character MD names fit). Spec 32 §2 / fix-list A1.13.
WATER_RESNAMES = frozenset({'HOH', 'WAT', 'DOD', 'H2O', 'TIP', 'TIP3', 'TIP4',
                            'SOL', 'T3P', 'SPC'})

_ATOM_RECORDS = ('ATOM  ', 'HETATM')
_WATER_DROP_RECORDS = ('ATOM  ', 'HETATM', 'ANISOU', 'SIGATM', 'SIGUIJ')


def _resname(line):
    return line[17:21].strip()


def filter_waters(text):
    """``(kept_text, n_dropped)``: ``text`` with the waters of a protein removed.

    A structure taken straight from the RCSB carries its crystallographic waters,
    which ``pdbread`` would otherwise count as protein (electrons, radii, mass, hence
    ``protvol``, coverage and the density profile; for XPR also the mass centroid).
    The rule (spec 32 §2): when the file has at least one ``ATOM`` record whose
    residue is not a water -- i.e. it is a protein file -- every ``ATOM``/``HETATM``
    record of a residue in :data:`WATER_RESNAMES` is dropped, together with that
    atom's ``ANISOU``/``SIGATM``/``SIGUIJ`` lines. Everything else is kept unchanged:
    ions, ligands, the ``CAL`` calcium, and the whole of a file with no protein
    residues (the all-HETATM clusters ``Data/Nd9.pdb`` and ``Data/Pr4.pdb``, whose
    two waters are bound into the cluster). ``n_dropped`` counts atom records only.
    Without anything to drop, ``text`` is returned as is.
    """
    lines = text.splitlines(True)
    is_protein = any(ln.startswith('ATOM  ') and _resname(ln) not in WATER_RESNAMES
                     for ln in lines)
    if not is_protein:
        return text, 0
    kept, n = [], 0
    for ln in lines:
        if ln.startswith(_WATER_DROP_RECORDS) and _resname(ln) in WATER_RESNAMES:
            n += ln.startswith(_ATOM_RECORDS)
            continue
        kept.append(ln)
    if n == 0:
        return text, 0
    return ''.join(kept), n


class _EveryRecordBuilder(StructureBuilder):
    """Bio.PDB's builder, except that no ATOM/HETATM record is thrown away.

    Fix-list A1.19. Bio.PDB's residue model discards, under ``PERMISSIVE`` (and
    ``QUIET`` hides the warning), two kinds of record that are real atoms:

      * an atom whose name is already present in its residue, with a blank altloc
        (Open Babel writes clusters as one ``UNL`` residue with every carbon ``C``);
      * every atom of a HETERO residue whose records resume after another residue's,
        because the re-entered residue is built anew, refused by the chain, and
        filled while detached.

    ``Data/Nd9.pdb`` (131 records) and ``Data/Pr4.pdb`` (69) hit both and read as 5
    and 2 atoms. Here a repeated name is kept under a unique internal id (``name``,
    hence the element guess and the ``CAL`` override, is untouched), and a re-entered
    hetero residue is resumed, as Bio.PDB already does for a standard residue.
    Everything Bio.PDB does not discard -- altlocs, which still count once at the
    highest occupancy, disordered residues, models -- goes through it unchanged.
    """

    def init_residue(self, resname, field, resseq, icode):
        if field != " ":
            res_id = ("H_" + resname if field == "H" else field, resseq, icode)
            if self.chain is not None and self.chain.has_id(res_id):
                self.residue = self.chain[res_id]
                return
        super().init_residue(resname, field, resseq, icode)

    def init_atom(self, name, coord, b_factor, occupancy, altloc, fullname, *args, **kw):
        try:
            super().init_atom(name, coord, b_factor, occupancy, altloc, fullname,
                              *args, **kw)
        except PDBConstructionException:
            # Only the blank-altloc ``residue.add`` refusing a repeated name is
            # rescued; ``self.atom`` is then the atom just built and not yet added.
            residue, atom = self.residue, self.atom
            if (altloc != " " or residue is None or atom is None
                    or not residue.has_id(atom.get_id())
                    or residue[atom.get_id()] is atom):
                raise
            k = 2
            while residue.has_id("%s#%d" % (atom.get_id(), k)):
                k += 1
            atom.id = "%s#%d" % (atom.get_id(), k)
            residue.add(atom)


def parse_structure(source):
    """Bio.PDB structure of ``source`` (a path or a text stream), every record kept.

    The one parser for templates (``pdbread`` and ``XLayersPDB_dev_smooth``); see
    :class:`_EveryRecordBuilder`.
    """
    parser = Bio.PDB.PDBParser(QUIET=True, structure_builder=_EveryRecordBuilder())
    return parser.get_structure('struct', source)


@lru_cache(maxsize=32)
def pdb_text(fname):
    """``(kept_text, n_dropped)`` for the file ``fname``, via :func:`filter_waters`.

    The one source of the atoms both the model (``pdbread``) and the 3-D viewer
    (``NGLViewerDialog.scene_cfg_from_func``) see, so the two cannot disagree on
    where the protein's top is.
    """
    with open(fname) as fh:
        return filter_waters(fh.read())

try:
    from mendeleev.fetch import fetch_table
except Exception:  # pragma: no cover - depends on mendeleev version
    fetch_table = None
    from mendeleev import get_table


@lru_cache(maxsize=1)
def _element_table():
    """Return the ``{symbol: [atomic_number, vdw_radius, atomic_weight]}`` map.

    Fetched from mendeleev once per process (the fetch is the slow part of a PDB
    read on a cold cache).  Mirrors the original inline fetch in XLayersPDB.pdbread.
    """
    if fetch_table is not None:
        ptable = fetch_table('elements')[['symbol', 'atomic_number', 'vdw_radius', 'atomic_weight']]
    else:
        ptable = get_table('elements')[['symbol', 'atomic_number', 'vdw_radius', 'atomic_weight']]
    return ptable.set_index('symbol').T.to_dict('list')


def _lookup(atominfo, element, atom_name, fname):
    """``atominfo`` row for a Bio.PDB element symbol, tolerating its casing.

    mendeleev keys the table by proper-case symbols (``Nd``, ``Zn``, ``Ca``) while
    Bio.PDB upper-cases what it reads from the element columns and what it guesses
    from an atom name, so ANY two-letter element missed the table and raised a bare
    ``KeyError: 'ND'`` from inside the cache -- reproduced on ``Data/Nd9.pdb``.
    Single-letter elements (the whole of a plain protein: C, N, O, S, H) were
    unaffected, which is why it went unnoticed; selenomethionine, a bound Zn/Mg/Fe,
    or a chloride would each have hit it.

    Exact key first, so nothing that already worked can change; then the
    capitalised form; then a message that names the file and the atom.
    """
    for key in (element, str(element).capitalize()):
        if key in atominfo:
            return atominfo[key]
    raise KeyError(
        "%s: no element data for atom %r (Bio.PDB element %r). If the PDB leaves "
        "columns 77-78 blank, Bio.PDB guesses the element from the atom NAME, and "
        "for a non-standard atom that guess is often wrong -- set the element "
        "column, or add a name override next to the CAL one in pdb_cache.pdbread."
        % (fname, atom_name, element))


@lru_cache(maxsize=32)
def pdbread(fname):
    """Parse ``fname`` and return per-atom ``(x, y, z, electrons, radius, mass)``.

    Keyed on ``fname`` alone, so all XLayersPDB* instances reading the same file
    share one parse.  Body is the byte-for-byte equivalent of the original
    ``XLayersPDB.pdbread`` method (element table now via ``_element_table()``).

    **``mass`` is load-bearing geometry for XLayersPDB_XPR**, not bookkeeping. Since
    XPR's 2026-09-08 revision it re-centres the coordinates on the MASS centroid and
    measures ``protins`` from there, so a mis-typed atom moves the zero of the
    insertion parameter. The ``CAL`` override below therefore has to set the mass as
    well as the electron count and the radius -- upstream ``XPRsim._import_pdb``
    overrides only the latter two and takes the mass from ``atom.element``, which on
    a blank element column Bio.PDB guesses as ``'C'``; that is worth 0.0345 A of
    centroid shift on ``XPR-main/test_data/protein.pdb``. Audited 2026-09-08 over
    the 18 structures in ``Data/`` and ``../xpr-seeding-study``: every ``CAL`` is
    correctly given calcium's 40.078 here.

    Crystallographic waters of a protein structure are not read (spec 32, fix-list
    A1.13; the rule is :func:`filter_waters`), and a warning names how many were
    dropped. A file with nothing to drop is parsed from disk exactly as before.

    Every other ATOM/HETATM record is an atom, including names repeated inside one
    residue and re-entered hetero residues (fix-list A1.19, :func:`parse_structure`).
    """
    atominfo = _element_table()

    kept, n_dropped = pdb_text(fname)
    if n_dropped:
        warnings.warn("%s: dropped %d water atom(s) from a protein structure "
                      "(crystallographic solvent is not protein); ions and ligands "
                      "are kept" % (fname, n_dropped))
        struct = parse_structure(io.StringIO(kept))
    else:
        struct = parse_structure(fname)

    radius = np.zeros(len(list(struct.get_atoms())))
    electrons = np.zeros(len(list(struct.get_atoms())))
    mass = np.zeros(len(list(struct.get_atoms())))
    coord = np.zeros((len(list(struct.get_atoms())), 3))

    ind = 0

    for atom in struct.get_atoms():
        coord[ind, :] = atom.coord
        if atom.name == 'CAL':
            electrons[ind] = atominfo['Ca'][0]
            radius[ind] = atominfo['Ca'][1] / 100
            mass[ind] = atominfo['Ca'][2]
        else:
            row = _lookup(atominfo, atom.element, atom.name, fname)
            electrons[ind] = row[0]
            radius[ind] = row[1] / 100
            mass[ind] = row[2]
        ind += 1

    xcoord = np.squeeze(coord[:, 0])
    ycoord = np.squeeze(coord[:, 1])
    zcoord = np.squeeze(coord[:, 2])

    return xcoord, ycoord, zcoord, electrons, radius, mass
