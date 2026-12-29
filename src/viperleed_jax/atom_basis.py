"""Module atom_basis of viperleed_jax."""

__authors__ = ('Alexandra M. Imre (@alexmiame)',)
__created__ = '2024-10-14'
__copyright__ = 'Copyright (c) 2023-2026 ViPErLEED developers'
__license__ = 'GPLv3+'

from collections import namedtuple

import numpy as np
from viperleed.calc.files.new_displacements.tokens.target import TargetToken

SiteEl = namedtuple('SiteEl', ['site', 'element'])

# Note: The naming of these clasess may still need to be discussed.
# They are different from the atom class in base viperleed calc. It may make
# sense to merge the AtomBasis into viperleed.calc's Slab class.


# Currently, the internal numbering is a bit inconsitent.
# Atom numbers start at 1, but layer numbers start at 0.


class TargetSelectionError(ValueError):
    """Error raised if target selection goes wrong."""


class Atom:
    """One scatterer: an atom of the slab with one element that can occupy it.

    An atom that can be occupied by several elements is represented by
    one `Atom` per element.

    Parameters
    ----------
    atom : viperleed.calc.classes.atom.Atom
        The atom in the slab.
    site_element : SiteEl
        The site label and the chemical element of the scatterer.
    """

    def __init__(self, atom, site_element):
        self.atom = atom
        self.site_element = site_element
        self.num = atom.num
        self.layer = atom.layer.num
        self.symrefm = atom.symrefm

    @property
    def site(self):
        """Label of the site the atom belongs to."""
        return self.site_element.site

    @property
    def element(self):
        """Chemical element of the scatterer."""
        return self.site_element.element

    # With no reference calculation in between, a search block starts from
    # the result of the previous one. There are two ways how the slab can
    # hold this result: as positions, vibration amplitudes, and occupations
    # that differ from oriState, the state of the reference calculation, or
    # as offsets, after slab.restoreOriState(). In both cases, the offsets
    # also hold the differences between elements or atoms at one site. The
    # offsets from VIBROCC count as a previous result, too.

    @property
    def starting_displacement(self):
        """Displacement from the reference calculation at the start.

        In Angstrom and LEED coordinates (z, x, y), positive z into
        the bulk.
        """
        # Same coordinates as cartpos: (x, y, z), positive z into the bulk
        displacement = np.zeros(3)
        if self.atom.oriState is not None:
            change = self.atom.pos - self.atom.oriState.pos
            change -= np.round(change)  # atoms may move to another cell
            displacement += self.atom.slab.ucell @ change
            displacement[2] *= -1
        displacement += self.atom.offset_geo.get(self.element, 0.0)
        return displacement[[2, 0, 1]]

    @property
    def starting_vib_amp(self):
        """Vibration amplitude at the start, including the offset."""
        offset = self.atom.offset_vib.get(self.element, 0.0)
        return self.atom.site.vibamp[self.element] + offset

    @property
    def starting_occupation(self):
        """Occupation at the start, including the offset."""
        offset = self.atom.offset_occ.get(self.element, 0.0)
        return self.atom.site.occ[self.element] + offset

    def __repr__(self):
        """Return a string representation of the scatterer."""
        return (
            f'BaseScatterer(num={self.num}, layer={self.layer}, '
            f'site={self.site}, element={self.element})'
        )


class AtomBasis:
    """Collection of all non-bulk scatterers of a slab.

    The basis contains one `Atom` for each combination of a non-bulk atom
    and a chemical element that can occupy its site. Its order defines the
    scatterer index used throughout the package, e.g., for the leaves of
    the displacement trees and for arrays with one entry per scatterer.
    The basis can be iterated over and indexed like a sequence.

    Parameters
    ----------
    slab : viperleed.calc.classes.slab.Slab
        The slab from which to take the atoms, sites and symmetry links.

    Attributes
    ----------
    site_elements : tuple of SiteEl
        All combinations of site and element in the slab.
    scatterers : tuple of Atom
        The scatterers, in the order of the atoms in the slab.
    atom_number_symmetry_links : tuple of list of int
        For each group of symmetry-linked atoms, the atom numbers.
    symmetry_links : tuple of list of Atom
        Groups of symmetry-linked scatterers. Linked atoms give one group
        per element, as only scatterers with the same site and element are
        linked.
    """

    def __init__(self, slab):
        self.site_elements = self._get_site_elements(slab)
        self.scatterers = self._get_atom_basis(slab)
        symmetry_links, atom_number_symmetry_links = [], []
        for linklist in slab.linklists:
            link_numbers = [at.num for at in linklist]
            atom_number_symmetry_links.append(link_numbers)
            reference_atom_number = link_numbers[0]
            reference_scatterers = [
                scatterer
                for scatterer in self.scatterers
                if scatterer.num == reference_atom_number
            ]
            site_elements = [scat.site_element for scat in reference_scatterers]
            for site_element in site_elements:
                symmetry_links.append(
                    [
                        scatterer
                        for scatterer in self.scatterers
                        if scatterer.site_element == site_element
                        and scatterer.num in link_numbers
                    ]
                )
        self.atom_number_symmetry_links = tuple(atom_number_symmetry_links)
        self.symmetry_links = tuple(symmetry_links)

    def __iter__(self):
        """Iterate over the scatterers."""
        return iter(self.scatterers)

    def __getitem__(self, index):
        """Return the scatterer(s) at `index`."""
        return self.scatterers[index]

    def __len__(self):
        """Return the number of scatterers."""
        return len(self.scatterers)

    @property
    def atom_ids(self):
        """Atom number of each scatterer, in the order of the basis."""
        ids = [scat.atom.num for scat in self.scatterers]
        return tuple(ids)

    @property
    def max_atom_number(self):
        """Highest atom number among the scatterers."""
        return max(scat.num for scat in self)

    @staticmethod
    def _get_site_elements(slab):
        """Get the site elements from the slab.

        Parameters
        ----------
        slab (Slab): The slab object for which to retrieve the site-elements.

        Returns
        -------
        tuple: A tuple of SiteEl namedtuples representing the site elements.
        """
        site_elements = []
        for site in slab.sitelist:
            if site.mixedEls:
                site_elements.extend(
                    [SiteEl(site.label, el) for el in site.mixedEls]
                )
            else:
                site_elements.append(SiteEl(site.label, site.el))
        return tuple(site_elements)  # read only from here on out

    def _get_atom_basis(self, slab):
        """Get the atom site elements for a given slab.

        Parameters
        ----------
        slab (Slab): The slab object for which to retrieve the
            atom-site-elements.

        Returns
        -------
        tuple: A tuple of BaseScatterer objects representing the atom site
            elements.
        """
        atom_basis = []
        non_bulk_atoms = [at for at in slab.atlist if not at.is_bulk]

        for at in non_bulk_atoms:
            for site in slab.sitelist:
                if site.label == at.site.label:
                    break
            for siteel in self.site_elements:
                if siteel.site == at.site.label:
                    atom_basis.append(Atom(at, siteel))
        return tuple(atom_basis)  # read only from here on out

    def _selection_mask_from_target_token(self, target_token):
        """Select base scatterers that match the target specification."""
        mask = np.full(len(self), fill_value=True)

        # mask based on the site
        matches = np.array(
            [target_token.regex.match(bs.site) is not None for bs in self]
        )
        mask = mask & matches

        # mask based on the labels
        label_mask = mask.copy()

        # Atom numbers and layers, if both given, select their union
        # (restricted by the label). If only one is given, that one applies.
        selected_by_num_or_layer = None

        if target_token.nums is not None:
            # check range for nums
            if any(num < 1 for num in target_token.nums):
                msg = (
                    f'Invalid atom number for target: {target_token.target_str}'
                )
                raise TargetSelectionError(msg)
            num_mask = np.array([bs.num in target_token.nums for bs in self])
            # check if any of the given nums have the wrong label
            wrong_label = np.logical_and(num_mask, ~label_mask)
            if np.any(wrong_label):
                msg = (
                    'Atom numbers do not match label for target: '
                    f'{target_token.target_str}'
                )
                raise TargetSelectionError(msg)
            selected_by_num_or_layer = num_mask

        if target_token.layers is not None:
            layer_mask = np.array(
                # TODO: layer counting from 1; can we unify this somewhere?
                [bs.layer + 1 in target_token.layers for bs in self]
            )
            if selected_by_num_or_layer is None:
                selected_by_num_or_layer = layer_mask
            else:
                selected_by_num_or_layer = (
                    selected_by_num_or_layer | layer_mask
                )

        if selected_by_num_or_layer is not None:
            mask = mask & selected_by_num_or_layer

        if mask.sum() == 0:
            msg = f'No atoms selected for TargetToken: {target_token}'
            raise TargetSelectionError(msg)

        return mask

    def target_selection_mask(self, targets):
        """Take the 'or' of all targets, combining masks."""
        if not all(isinstance(target, TargetToken) for target in targets):
            raise TargetSelectionError(
                'All supplied targets must be of TargetToken type.'
            )

        combined_mask = np.full(len(self), fill_value=False)
        for target in targets:
            combined_mask = (
                combined_mask | self._selection_mask_from_target_token(target)
            )
        return combined_mask

    def element_selection_mask(self, elements):
        """Select atoms based on their element.

        Parameters
        ----------
        elements : iterable of str
            List of element symbols to select.

        Returns
        -------
        np.ndarray
            A boolean mask array where True indicates the atom is selected.
        """
        try:
            _elements = list(elements)
        except TypeError as err:
            raise TypeError(
                'elements must be an iterable of element symbols.'
            ) from err

        mask = np.array([bs.element in _elements for bs in self])
        if not np.any(mask):
            msg = f'No atoms found for elements: {_elements}'
            raise TargetSelectionError(msg)
        return mask
