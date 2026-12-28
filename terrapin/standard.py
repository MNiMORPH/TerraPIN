#! /usr/bin/env python
"""
The standard TerraPIN cross-section: two one-wall units sharing a mobile channel.

Where the symmetric model (terrapin.Terrapin) holds the channel at a fixed lateral
position and evolves the valley in symmetric bulk, the standard model resolves the
channel's position on the valley floor. It is built from two one-wall
half-sections -- a left unit occupying x <= x_ch and a right unit occupying
x >= x_ch -- that share a channel at the mobile position x_ch. An external driver
supplies x_ch (and the vertical motions); TerraPIN does the geometry.

The one-wall engine in terrapin.geometry is reused unchanged: it builds a wall
rising up-valley to the left of a channel at x = 0. This module is the thin
composition layer that applies it to both walls at an arbitrary x_ch, by working
in a frame translated so the channel sits at x = 0 and reflecting that frame about
the channel for the right unit. So "the unit code is shared" is literal --
geometry.py stays a one-wall engine, and asymmetry lives only in the composition.

This is a work in progress: incision (both walls) is in place; migration,
avulsion, aggradation, and talus dynamics are to follow.
"""
import numpy as np
from matplotlib import pyplot as plt
from shapely.geometry import box, LineString, Polygon
from shapely.affinity import scale, translate
from shapely.ops import unary_union

from . import geometry
from . import plotting

__all__ = ["StandardTerrapin"]


def _reflect(geom, x0=0.0):
    """Reflect a geometry about the vertical line x = x0."""
    return scale(geom, xfact=-1.0, yfact=1.0, origin=(x0, 0.0))


class StandardTerrapin(object):
    """
    Terraces Put Into Numerics -- the standard model: two one-wall units (left and
    right) sharing a mobile channel on the valley floor between them.
    """
    def __init__(self):
        self.bodies = None          # {name: shapely Polygon}: the material bodies
        self.x_ch = 0.              # channel lateral position [m] (mobile)
        self.z_ch = None            # channel-bed elevation [m]
        self.channel_width = 0.     # flat width the incising river carves [m]
        self.channel_depth = 0.     # channel depth an avulsion cuts on landing [m]
        self.repose_angles = None   # {lithology: angle of repose [degrees]}
        self.lambda_p = 0.35        # default porosity lambda_p (bulk -> solid via 1 - lambda_p)
        self.porosities = {"bedrock": 0.0}  # per-lithology lambda_p; bedrock 0, else self.lambda_p
        self.valley_width = None    # emergent wall-to-wall floor width (compute_valley_width)
        self.eroded = None          # {name: area}: material removed by the last cut
        self.deposited = 0.         # material laid down by the last operation [bulk area]
        self.area_out = 0.          # net BULK area exported by the last operation
        self.sediment_out = 0.      # net SOLID volume exported (bulk * (1 - porosity)) -- the river's load
        self._n_fill = 0            # counter so each aggradation gets its own body
        self._n_belt = 0            # counter so each channel-belt deposit gets its own body
        self.provenance = {}        # {name: {kind, lithology, age, lambda_p}}
        self.surfaces = []          # [{kind, z, abandoned}]: surfaces + their abandonment age

    # ----------------------------- configuration -----------------------------

    def set_bodies(self, bodies):
        """Set the material bodies: a dict {name: shapely Polygon} spanning the
        full valley (both sides of the channel). The initial bodies are
        pre-existing, so their formation age is unknown (None)."""
        self.bodies = dict(bodies)
        for name in self.bodies:
            self._record_deposit(name, kind="initial", age=None)
        miny = unary_union(list(self.bodies.values())).bounds[1]
        for z, _x_far, _x_near in geometry.treads_above(self.bodies, miny - 1.):
            self._record_surface("initial", z, abandoned=None)

    def set_channel_position(self, x_ch):
        """Set the channel's lateral position on the valley floor."""
        self.x_ch = x_ch

    def set_channel_elevation(self, z_ch):
        """Set the channel-bed elevation."""
        self.z_ch = z_ch

    def set_channel_width(self, channel_width):
        """Set the flat channel width the incising river carves (default 0)."""
        self.channel_width = channel_width

    def set_channel_depth(self, channel_depth):
        """Set the channel depth an avulsion cuts into the surface where it lands."""
        self.channel_depth = channel_depth

    def set_repose_angles(self, repose_angles):
        """Set the angle of repose of each lithology: {lithology: degrees}."""
        self.repose_angles = repose_angles

    def set_porosity(self, lambda_p):
        """Set the sediment porosity lambda_p -- the default for every lithology
        except any overridden in `porosities` (bedrock is 0). Bodies convert their
        bulk area to solid sediment volume as area * (1 - porosity)."""
        self.lambda_p = lambda_p

    def set_porosities(self, porosities):
        """Override porosity per lithology, e.g. {'bedrock': 0.0, 'alluvium': 0.4}.
        Lithologies not listed fall back to lambda_p; recorded on each body at
        deposition, so later changes affect only bodies made afterwards."""
        self.porosities = dict(porosities)

    # -------------------------- operations (told to it) ----------------------

    def establish_channel(self):
        """Cut the initial channel into the current ground at x_ch: its top sits at
        the local surface and its bed one channel depth below, carved out of the
        existing material (which forms its banks). Use once at setup so the model
        starts with a real, bank-bounded channel rather than a bed drawn at the
        surface. No-op with zero channel depth or width."""
        if self.channel_depth <= 0 or self.channel_width <= 0:
            return
        surface = self._surface_elevation(self.x_ch)
        if surface is None:
            return
        self.z_ch = surface - self.channel_depth
        half_width = self.channel_width / 2.
        channel = box(self.x_ch - half_width, self.z_ch,
                      self.x_ch + half_width, surface)
        self.bodies = {n: g.difference(channel) for n, g in self.bodies.items()}
        self._coalesce_bodies()

    def incise(self, z_ch, age=None):
        """
        Incise the channel bed to z_ch at the current position x_ch, cutting BOTH
        walls: a flat channel of the current width with a material-following repose
        wall rising up-valley on each side. Eroded material is swept away as
        sediment.

        Incision is an abandoning event: every surface it strands above the new bed
        -- straths, buried-then-exposed benches, the valley margins on both sides --
        becomes a terrace. The optional `age` (a point, or a (start, end) span) is
        stamped on each surface newly abandoned by this cut.
        """
        self._abandon_stranded(z_ch, age)
        # incision is the in-place (x unchanged) case of the erosion sweep: both
        # walls are cut, the strath is the flat floor at z_ch
        self._sweep_erode(self.x_ch, z_ch)
        self._fill_banks(age)
        self._coalesce_bodies()

    def migrate(self, x_new, at_capacity=False, age=None):
        """
        Migrate the channel laterally to x_new at the current bed elevation,
        planing a strath across the swept corridor and undercutting the wall it
        advances INTO. The channel bed sweeps the whole corridor, so it erodes
        EVERYTHING above the bed there: the channel cannot slide under an overhang
        (an isolated body or valley-wall alluvium hanging over the swept ground is
        cut through, not left overhanging). Geometrically the removed region is the
        full column across the corridor -- from the retreating bank to the advancing
        bank -- unioned with a repose wedge that grades the advancing wall beyond it.
        The retreating side's wall is left untouched (its strath is abandoned, and
        can shed talus later).

        Whether the channel leaves sediment behind depends on the caller (it can
        change through time): with at_capacity=True the channel is transporting at
        capacity and leaves ~one channel depth of channel-belt alluvium above the
        planed bedrock strath (a deposit, with formation age `age`), everywhere it
        swept except the active channel itself; with at_capacity=False (default) it
        is net erosional and planes a clean strath, exporting everything. The
        reported sediment_out is the net export (eroded minus any belt deposited).
        """
        if x_new == self.x_ch:
            self.eroded = {n: 0.0 for n in self.bodies}
            self.deposited = 0.0
            self.area_out = 0.0
            self.sediment_out = 0.0
            return
        # migration is the horizontal (z unchanged) case of the sweep
        self.sweep(x_new, self.z_ch, at_capacity=at_capacity, age=age)

    def avulse(self, x_new, age=None):
        """
        Avulse the channel to x_new: a discontinuous hop. Unlike migration, the old
        channel is abandoned IN PLACE and the ground between old and new positions
        is NOT planed -- so the vacated belt is preserved, to be buried by later
        aggradation. Where it lands, the new channel cuts down one channel depth
        below the local surface, a vertical-banked slot one channel width wide.

        Above the channel top, where the cut passes through HIGHER valley-wall
        material, that material is undercut and fails back to its angle of repose --
        so the exposed wall snaps to repose, it is not left standing vertical, and it
        is never left overhanging (the removal reaches the full column above the bed).
        On flat ground nothing stands above the channel top, so the banks stay
        vertical and the eroded volume is just width x depth. The eroded material is
        exported as sediment.

        The avulsion abandons the old channel now, so the optional `age` is stamped
        on the abandoned channel floor -- its terrace age is this avulsion, not a
        later incision that might strand it.
        """
        self._record_surface("channel", self.z_ch, abandoned=age)
        surface = self._surface_elevation(x_new)
        z_bed = surface - self.channel_depth
        half_width = self.channel_width / 2.
        # The channel slot: a vertical-banked box (width x depth), plus the full
        # column above it so nothing is left overhanging.
        ceiling = unary_union(list(self.bodies.values())).bounds[3] + 1.0
        block = box(x_new - half_width, z_bed, x_new + half_width, ceiling)
        # Grade the valley-wall material ABOVE the channel top back to repose, so the
        # exposed wall lies at its angle of repose rather than standing vertical.
        walls = unary_union([
            self._wall_wedge(surface, half_width, x_new, "left"),
            self._wall_wedge(surface, half_width, x_new, "right")])
        self._remove(unary_union([block, walls]))
        self.x_ch = x_new
        self.z_ch = z_bed
        self._coalesce_bodies()

    def aggrade(self, z_fill, age=None):
        """
        Fill the valley with alluvium up to the level z_fill. Each aggradation is
        stored as its own body ('alluvium_fill_N'), so repeated fills accumulate.
        Aggradation does not depend on the channel position: it fills whatever open
        void lies below z_fill across the valley -- overbank floodplain, and burying
        any abandoned channel left by an avulsion.

        The fill is a floodplain deposit and carries its formation age: the optional
        `age` (a point or a (start, end) span). Its top is the live floodplain
        surface until a later incision strands it as a fill terrace.
        """
        # aggradation is the in-place (x unchanged) case of the deposition sweep:
        # the bed rises to z_fill - channel_depth
        self.sweep(self.x_ch, z_fill - self.channel_depth, age=age)

    def sweep(self, x1, z1, at_capacity=False, age=None):
        """
        Move the channel from its current position to (x1, z1) -- the unified
        motion of which incise, migrate, and aggrade are special cases.

        A level or downward move ERODES: the bed planes a strath across the swept
        corridor (SLOPED if the move is also lateral -- lateral planation while
        incising) and grades the advancing wall to repose; with at_capacity it
        leaves a channel-belt over the strath. An upward move DEPOSITS: the valley
        fills to the new floodplain surface, leaving the channel open and a
        channel-belt below its bed. Which one happens is read from the geometry --
        whether the new bed lies below or above the current one -- not by a flag.

        Special cases: incise = in-place drop (x1 == x_ch), migrate = level move
        (z1 == z_ch), aggrade = in-place rise. A diagonal DROP leaves a SLOPED
        strath (lateral planation while incising -- the new capability). A RISE
        fills to a FLAT floodplain surface: a floodplain is horizontal in
        cross-section, so aggradation fills flat whether or not the channel also
        moves laterally (there is no sloped-deposition analogue). (incise()
        additionally abandons stranded surfaces and lines its banks; call it for
        that bookkeeping.)
        """
        if z1 > self.z_ch:
            self._sweep_deposit(x1, z1, age)
        else:
            self._sweep_erode(x1, z1, at_capacity=at_capacity, age=age)
        self._coalesce_bodies()

    # ---------------------------- hillslope processes ------------------------

    def retreat(self, side, dx, age=None):
        """
        Slope retreat on a valley wall ('left' or 'right') -- the model's hillslope
        (river-absent) counterpart to the channel's fluvial work.

        The EXPOSED face (above any talus already at its base) steps back parallel
        by dx, and the shed rock piles as TALUS (colluvium) against the wall base,
        its free surface at the colluvium angle of repose. The apron buries the
        lower face, so repeated calls retreat only the still-exposed face and the
        pile grows against the retreating wall (the retreat decelerates as more face
        is shielded). Mass is conserved: the shed rock becomes the talus solid.

        Supply an optional age (a point or a (start, end) span) for this event.
        A growing apron records the span from the first addition to the latest,
        in the driver's time order. An undated addition leaves the span unknown
        until the river removes the apron and a new one begins.

        The talus is placed by geometry.colluvial_pile in the bounded wall-strath
        corner; the cumulative shed volume is read back from the existing pile
        (pile area * (1 - lambda_p)), so no extra state is tracked. The right wall
        is handled in a frame reflected about the channel, like the fluvial walls.
        """
        strath_z = self._strath_z(side)             # flat ground at the wall foot
        minx, _, maxx, _ = unary_union(list(self.bodies.values())).bounds
        top_z = self._surface_elevation(minx + 1.0 if side == "left" else maxx - 1.0)
        tname = "colluvium_%s" % side
        talus = self.bodies.get(tname)
        has_talus = talus is not None and not talus.is_empty
        h = talus.bounds[3] if has_talus else strath_z      # current burial top
        rock = self._rock()
        # retreat the EXPOSED rock face (above the talus) parallel by dx
        openair = box(minx - 1.0, strath_z, maxx + 1.0, top_z + 5.0).difference(rock)
        if side == "left":
            band = box(minx - 1.0, h + 1.0e-9, self.x_ch, top_z + 5.0)
            voidbox = box(minx - 1.0, strath_z, self.x_ch, top_z)
            xoff = -dx
        else:
            band = box(self.x_ch, h + 1.0e-9, maxx + 1.0, top_z + 5.0)
            voidbox = box(self.x_ch, strath_z, maxx + 1.0, top_z)
            xoff = dx
        slab = rock.intersection(translate(openair, xoff=xoff)).intersection(band)
        # Migration can leave empty channel belts. GEOS cannot always overlay
        # an empty polygon with a slab containing both lines and polygons.
        exposed = {n for n, g in self.bodies.items() if "colluvium" not in n and not g.is_empty}
        self.eroded = {n: (g.intersection(slab).area if n in exposed else 0.0)
                       for n, g in self.bodies.items()}
        self.bodies = {n: (g.difference(slab) if n in exposed else g)
                       for n, g in self.bodies.items()}
        shed = sum(self.eroded.values())            # bulk rock removed
        shed_solid = self._eroded_solid()           # its solid (bedrock full, alluvium * (1-lambda))
        # cumulative talus SOLID = existing pile + this event, re-placed as one apron.
        # colluvial_pile fluffs SOLID into talus bulk, so pass solid (alluvium, already
        # at porosity lambda, does not re-fluff; only the bedrock fraction expands).
        old_solid = talus.area * (1.0 - self.lambda_p) if has_talus else 0.0
        void = voidbox.difference(self._rock())
        if void.is_empty:
            self.deposited = 0.0
            self.area_out = shed
            self.sediment_out = shed_solid          # nothing piled -> all exported
            self._coalesce_bodies()
            return
        if void.geom_type != "Polygon":
            void = max(void.geoms, key=lambda g: g.area)
        if side == "right":                         # reflect so the apron leans right
            void = _reflect(void, self.x_ch)
        pile, overflow = geometry.colluvial_pile(
            old_solid + shed_solid, void, self.repose_angles["colluvium"], self.lambda_p)
        if side == "right":
            pile = _reflect(pile, self.x_ch)
        self.bodies[tname] = pile
        self.deposited = pile.area - (talus.area if has_talus else 0.0)
        previous = self.provenance.get(tname, {}).get("age") if has_talus else None
        if shed_solid <= 0 or self.deposited <= 0:
            age = previous
        elif has_talus:
            age = self._accumulation_age(previous, age)
        self._record_deposit(tname, kind="colluvium", age=age)
        self.area_out = shed - self.deposited                    # net bulk export
        self.sediment_out = shed_solid - self._solid(tname, self.deposited)   # net solid
        self._coalesce_bodies()

    # -------------------------------- outputs --------------------------------

    def compute_valley_width(self, _eps=1.0e-6):
        """The emergent valley-floor width at the channel bed z_ch -- the wall-to-wall
        span, measured from the geometry (a required coupling output).

        Unlike the symmetric model this makes NO symmetry assumption: it finds the
        left and right walls independently, so an off-centre channel gives the true
        total width. "Walls" are the CONFINING sides -- the pre-existing (kind
        'initial') bedrock + alluvium -- not the valley-floor deposits (channel belt,
        floodplain, talus), which lie between the walls and so do not narrow it.
        Returns inf if a wall is missing within the domain. (Measured at z_ch; when
        the valley has aggraded this is the width at the bed, a refinement for later.)
        """
        walls = unary_union([g for n, g in self.bodies.items()
                             if self.provenance.get(n, {}).get("kind") == "initial"
                             and not g.is_empty])
        if walls.is_empty:
            self.valley_width = float("inf")
            return self.valley_width
        minx, _, maxx, _ = walls.bounds
        z = self.z_ch + _eps
        left = LineString([(self.x_ch, z), (minx - 1.0, z)]).intersection(walls)
        right = LineString([(self.x_ch, z), (maxx + 1.0, z)]).intersection(walls)
        x_left = left.bounds[2] if not left.is_empty else float("-inf")   # right edge of left wall
        x_right = right.bounds[0] if not right.is_empty else float("inf")  # left edge of right wall
        self.valley_width = x_right - x_left
        return self.valley_width

    def terraces(self):
        """
        The terraces present now: flat benches of ground stranded above the
        channel, read from the live geometry across the whole valley (both sides),
        so re-incision or migration that eats into a bench shortens it to what
        survives. A terrace's age is its ABANDONMENT age -- when the river left it
        -- and nothing else; a fill's deposition age is the deposit's own, carried
        as `deposit_age`.

        Returns a list of dicts, valley-floor upward, each with z, x_near/x_far
        edges and width, kind ('strath', 'floodplain', 'initial'), age (the terrace
        age), body (the deposit it caps), deposit_age, and lithology.
        """
        out = []
        for z, x_far, x_near in geometry.treads_above(self.bodies, self.z_ch):
            surf = self._surface_at(z)
            if surf is None or surf.get("abandoned") is None:
                continue                       # a terrace is an ABANDONED surface
            xm = 0.5 * (x_far + x_near)
            body = geometry._material_at(self.bodies, xm, z - self._PROBE)
            prov = self.provenance.get(body, {})
            out.append({
                "z": z,
                "x_near": x_near,
                "x_far": x_far,
                "width": x_near - x_far,
                "kind": surf.get("kind", "initial"),
                "age": surf.get("abandoned"),
                "body": body,
                "deposit_age": prov.get("age"),
                "lithology": prov.get("lithology"),
            })
        return out

    @staticmethod
    def _fmt_age(age):
        """A compact string for an age -- a point or a (start, end) span."""
        if age is None:
            return "?"
        if isinstance(age, tuple):
            return "%g–%g" % age
        return "%g" % age

    # the standard model's fill categories, a view of the shared style table
    # (bedrock/colluvium by lithology; alluvium bodies by deposit kind)
    _STYLE = {k: plotting.STYLE[k]
              for k in ("bedrock", "initial", "floodplain", "channel", "colluvium")}

    def _category(self, name):
        """The body's fill category: lithology for bedrock/colluvium, else the
        deposit kind (initial/floodplain/channel) from its provenance."""
        litho = geometry._lithology(name)
        if litho in ("bedrock", "colluvium"):
            return litho
        return self.provenance.get(name, {}).get("kind", "initial")

    def plot(self, ax=None, show_terraces=True, label_ages=True):
        """
        Draw the full-valley cross-section, each body coloured by deposit kind
        (bedrock, initial alluvium, floodplain, channel-belt), the channel at
        (x_ch, z_ch), and (by default) the terraces overlaid as bold benches,
        optionally labelled by their abandonment age. Draws into `ax` if given,
        else makes a new figure; returns the axes.
        """
        if ax is None:
            _, ax = plt.subplots()
        plotting.draw_bodies(ax, self.bodies, self._category)
        if show_terraces:
            plotting.draw_terraces(ax, self.terraces(), self._fmt_age,
                                   label_ages=label_ages)
        if self.channel_width > 0 and self.channel_depth > 0:
            plotting.draw_channel_box(ax, self.x_ch, self.z_ch,
                                      self.channel_width, self.channel_depth)
        elif self._surface_elevation(self.x_ch) is not None:
            plotting.draw_channel_marker(ax, self.x_ch, self.z_ch, zorder=6)
        ax.set_xlabel("cross-valley distance [m]")
        ax.set_ylabel("elevation [m]")
        ax.set_aspect("equal")
        return ax

    # -------------------------------- helpers --------------------------------

    _PROBE = 1e-4       # vertical nudge to sample the material just under a surface

    @staticmethod
    def _accumulation_age(previous, addition):
        """Combine successive additions, including ages measured before present."""
        if previous is None or addition is None:
            return None
        start = previous[0] if isinstance(previous, tuple) else previous
        end = addition[1] if isinstance(addition, tuple) else addition
        return (start, end)

    def _record_deposit(self, name, kind, age):
        """Log a body's provenance: origin, formation age, and porosity lambda_p (so
        its bulk area converts to a solid sediment volume, area * (1 - lambda_p))."""
        litho = geometry._lithology(name)
        self.provenance[name] = {
            "kind": kind,
            "lithology": litho,
            "age": age,
            "lambda_p": self.porosities.get(litho, self.lambda_p),
        }

    def _lambda_p(self, name):
        """The porosity lambda_p stamped on a body (fallback: by lithology)."""
        p = self.provenance.get(name, {})
        return p.get("lambda_p",
                     self.porosities.get(geometry._lithology(name), self.lambda_p))

    def _solid(self, name, area):
        """Solid sediment volume of `area` of body `name`: area * (1 - lambda_p)."""
        return area * (1.0 - self._lambda_p(name))

    def _eroded_solid(self):
        """Solid sediment volume of the last cut, summed over the bodies it removed."""
        return sum(self._solid(n, a) for n, a in self.eroded.items())

    def _record_surface(self, kind, z, abandoned=None):
        """Log a surface and the age at which it was abandoned (its terrace age)."""
        self.surfaces.append({"kind": kind, "z": z, "abandoned": abandoned})

    def _surface_at(self, z, _tol=1e-5):
        """The most recently logged surface at elevation z, or None."""
        for surf in reversed(self.surfaces):
            if abs(surf["z"] - z) <= _tol:
                return surf
        return None

    def _abandon_stranded(self, z_new, age):
        """Stamp `age` on every exposed surface this incision strands above z_new.

        Read on the pre-incision geometry so the surfaces are intact. Surfaces
        already abandoned (or buried, hence not exposed) are left untouched; a
        stranded surface not yet logged -- a freshly cut floor -- is recorded here.
        """
        for z, x_far, x_near in geometry.treads_above(self.bodies, z_new):
            surf = self._surface_at(z)
            if surf is None:
                xm = 0.5 * (x_far + x_near)
                body = geometry._material_at(self.bodies, xm, z - self._PROBE)
                kind = "strath" if geometry._lithology(body) == "bedrock" else "floodplain"
                self._record_surface(kind, z, abandoned=age)
            elif surf["abandoned"] is None:
                surf["abandoned"] = age

    def _remove(self, wedge):
        """Difference an eroded wedge from the bodies, recording the mass balance:
        area_out is the bulk area removed, sediment_out the solid it yields a river."""
        self.eroded = {n: g.intersection(wedge).area for n, g in self.bodies.items()}
        self.bodies = {n: g.difference(wedge) for n, g in self.bodies.items()}
        self.deposited = 0.0
        self.area_out = sum(self.eroded.values())
        self.sediment_out = self._eroded_solid()

    def _rock(self):
        """The solid EXCLUDING talus: bedrock + alluvium, what the walls are made
        of. Slope retreat sources from this and pours talus (colluvium) beside it."""
        return unary_union([g for n, g in self.bodies.items()
                            if "colluvium" not in n and not g.is_empty])

    def _wall_wedge(self, z_ch, floor_half_width, x_axis, side):
        """One wall's eroded wedge, with the channel axis at x_axis.

        The one-wall engine builds a wall rising up-valley to the LEFT of a channel
        at x = 0. For the left wall it is used directly; for the right wall it is
        run in a frame reflected about the channel, then reflected back. In both
        cases the frame is translated so the channel axis sits at x = 0.
        """
        shifted = {n: translate(g, xoff=-x_axis) for n, g in self.bodies.items()}
        if side == "right":
            shifted = {n: _reflect(g) for n, g in shifted.items()}
        wedge = geometry.eroded_wedge(z_ch, shifted, self.repose_angles, floor_half_width)
        if side == "right":
            wedge = _reflect(wedge)
        return translate(wedge, xoff=x_axis)

    def _two_wall_wedge(self, z_ch, floor_half_width):
        """The combined eroded wedge of both walls' notch at the current x_ch."""
        return unary_union([
            self._wall_wedge(z_ch, floor_half_width, self.x_ch, "left"),
            self._wall_wedge(z_ch, floor_half_width, self.x_ch, "right")])

    def _sweep_erode(self, x1, z1, at_capacity=False, age=None):
        """Erode as the channel bed sweeps from (x_ch, z_ch) to (x1, z1).

        The channel bed traces the line to (x1, z1), leaving a strath: a ramp from
        the retreating bank down/up to the advancing bank, then the flat channel
        floor. Everything above that strath across the swept corridor is removed
        (full column -- no overhang), and the advancing wall is graded to repose
        (both walls when x1 == x_ch, the symmetric in-place cut = incision). The
        retreating wall is left (its strath abandoned). With at_capacity, a
        channel-belt of alluvium is left over the planed strath (a deposit).

        This is the erosion half of the unified sweep: incision is the x1 == x_ch
        (vertical) case, migration the z1 == z_ch (horizontal) case, and a diagonal
        sweep (both changing) leaves a SLOPED strath -- lateral planation while
        incising or aggrading.
        """
        x0, z0 = self.x_ch, self.z_ch
        hw = self.channel_width / 2.
        ceiling = unary_union(list(self.bodies.values())).bounds[3] + 1.0
        if x1 >= x0:                                    # rightward, or in-place
            strath = [(x0 - hw, z0), (x1 - hw, z1), (x1 + hw, z1)]
            corridor = Polygon(strath + [(x1 + hw, ceiling), (x0 - hw, ceiling)])
            walls = [self._wall_wedge(z1, hw, x1, "right")]
            if x1 == x0:                                # symmetric in-place cut
                walls.append(self._wall_wedge(z1, hw, x0, "left"))
        else:                                           # leftward
            strath = [(x1 - hw, z1), (x1 + hw, z1), (x0 + hw, z0)]
            corridor = Polygon([(x1 - hw, ceiling)] + strath + [(x0 + hw, ceiling)])
            walls = [self._wall_wedge(z1, hw, x1, "left")]
        self._remove(unary_union([corridor] + walls))
        self.deposited = 0.0
        self.z_ch = z1
        if at_capacity:
            self._deposit_channel_belt(x1, age)         # uses old self.x_ch + x1
        self.x_ch = x1

    def _sweep_deposit(self, x1, z1, age=None):
        """Deposit as the channel rises from (x_ch, z_ch) to (x1, z1), z1 > z_ch.

        The valley fills up to the new floodplain surface (z1 + channel_depth); the
        channel column is left open above its bed z1, and the fill in that column
        below the bed becomes CHANNEL-BELT deposit, the rest overbank FLOODPLAIN.
        This is the deposition half of the unified sweep; aggradation in place is
        the x1 == x_ch case. The fill is FLAT to z_fill (a floodplain is horizontal
        in cross-section), so a rise fills flat whether or not it also moves
        laterally -- there is no sloped-deposition analogue to the sloped strath.
        """
        z_fill = z1 + self.channel_depth                # floodplain surface
        name = "alluvium_fill_%d" % self._n_fill
        self.bodies, _ = geometry.aggrade(
            self.bodies, z_fill, self._domain(z_fill), name=name)
        fill = self.bodies[name]
        self.x_ch, self.z_ch = x1, z1
        half_width = self.channel_width / 2.
        self.deposited = fill.area
        belt_solid = 0.0
        if self.channel_depth > 0 and half_width > 0:
            column = box(x1 - half_width, z_fill - 1.0e6, x1 + half_width, z_fill)
            channel = box(x1 - half_width, z1, x1 + half_width, z_fill)  # open channel
            belt = fill.intersection(column).difference(channel)
            self.bodies[name] = fill.difference(column)                 # overbank
            if not belt.is_empty:
                belt_name = "channel_belt_%d" % self._n_belt
                self.bodies[belt_name] = belt
                self._record_deposit(belt_name, kind="channel", age=age)
                belt_solid = self._solid(belt_name, belt.area)
                self._n_belt += 1
            self.deposited = self.bodies[name].area + belt.area
        self._record_deposit(name, kind="floodplain", age=age)
        self._record_surface("floodplain", z_fill, abandoned=None)
        self._n_fill += 1
        # deposition is a sink: the river loses this solid to the fill (net export < 0)
        self.area_out = -self.deposited
        self.sediment_out = -(self._solid(name, self.bodies[name].area) + belt_solid)

    def _deposit_channel_belt(self, x_new, age):
        """Lay a channel-belt of alluvium, one channel depth thick, bank to bank.

        Because this is a MIGRATION (not aggradation), the belt is defined by the
        sweep: it fills the corridor from the retreating bank to the advancing bank
        -- min(old, new) - half_width to max(old, new) + half_width -- in the band
        from the strath (z_ch) up to bank-top (z_ch + channel_depth), minus the
        active channel. The alluvium comes from the channel's load, so it is a
        deposit (a sink) and reduces the net sediment exported: sediment_out
        becomes eroded minus deposited. (self.x_ch is still the old position here.)
        """
        z0, z1 = self.z_ch, self.z_ch + self.channel_depth
        half_width = self.channel_width / 2.
        lo = min(self.x_ch, x_new) - half_width     # retreating bank
        hi = max(self.x_ch, x_new) + half_width     # advancing bank
        solid = unary_union([g for g in self.bodies.values() if not g.is_empty])
        active = box(x_new - half_width, z0, x_new + half_width, z1)
        belt = box(lo, z0, hi, z1).difference(solid).difference(active)
        if belt.is_empty:
            return
        name = "channel_belt_%d" % self._n_belt
        self.bodies[name] = belt
        self._record_deposit(name, kind="channel", age=age)
        self._n_belt += 1
        self.deposited = belt.area
        self.area_out -= belt.area              # net bulk export = eroded - deposited
        self.sediment_out -= self._solid(name, belt.area)      # net solid export

    def _fill_banks(self, age=None):
        """Line the valley floor around the channel with a channel-depth alluvial
        layer, up to bank-top, leaving the channel open -- so the channel is
        bank-bounded and its top sits at the solid material beside it (review point
        2, "good enough for now"). The banks are channel-associated alluvium; being
        a deposit, they reduce the net exported sediment. No-op with zero channel
        depth or width, so the symmetric-reproduction invariant is unaffected.
        """
        if self.channel_depth <= 0 or self.channel_width <= 0:
            return
        z0, z1 = self.z_ch, self.z_ch + self.channel_depth
        half_width = self.channel_width / 2.
        minx, _, maxx, _ = unary_union(list(self.bodies.values())).bounds
        solid = unary_union([g for g in self.bodies.values() if not g.is_empty])
        channel = box(self.x_ch - half_width, z0, self.x_ch + half_width, z1)
        banks = box(minx, z0, maxx, z1).difference(solid).difference(channel)
        if banks.is_empty:
            return
        name = "channel_belt_%d" % self._n_belt
        self.bodies[name] = banks
        self._record_deposit(name, kind="channel", age=age)
        self._n_belt += 1
        self.deposited = banks.area
        self.area_out -= banks.area
        self.sediment_out -= self._solid(name, banks.area)

    def _domain(self, z_top):
        """A bounding box that spans the bodies and reaches above z_top."""
        minx, miny, maxx, maxy = unary_union(list(self.bodies.values())).bounds
        return box(minx, miny, maxx, max(maxy, z_top) + 1.)

    def _surface_elevation(self, x, _reach=1.0e6):
        """Elevation of the top of the solid column at cross-valley position x."""
        solid = unary_union([g for g in self.bodies.values() if not g.is_empty])
        hit = LineString([(x, -_reach), (x, _reach)]).intersection(solid)
        return None if hit.is_empty else hit.bounds[3]      # bounds[3] = maxy = top

    def _rock_surface(self, x, _reach=1.0e6):
        """Top of the ROCK column (bedrock + alluvium, no talus) at position x."""
        rock = self._rock()
        hit = LineString([(x, -_reach), (x, _reach)]).intersection(rock)
        return None if hit.is_empty else hit.bounds[3]

    def _strath_z(self, side, _step=0.25, _tol=0.05, _flat_run=2.0):
        """Elevation of the (assumed-flat) strath at the FOOT of the retreating wall
        on `side`. Scan the rock surface inward from the intact far edge: it descends
        the wall face, then flattens onto the strath at the base -- return that level.
        A flat only counts as the strath if it RUNS for _flat_run (so a short bench at
        a material contact partway down the wall is skipped, not mistaken for it).
        Reads the rock (talus excluded), so it holds once the base is buried, and it
        is the LOCAL strath by the wall, not the current channel bed (which may have
        since incised). Falls back to z_ch if no clear wall/strath is found."""
        minx, _, maxx, _ = self._rock().bounds
        x, xend = (minx + 1.0, self.x_ch) if side == "left" else (maxx - 1.0, self.x_ch)
        step = _step if side == "left" else -_step
        prev = self._rock_surface(x)
        descending = False
        while (step > 0 and x < xend) or (step < 0 and x > xend):
            x += step
            s = self._rock_surface(x)
            if s is None:
                prev = s
                continue
            if prev is not None and s < prev - _tol:
                descending = True                       # on the wall face
            elif descending and prev is not None and abs(s - prev) <= _tol:
                if self._flat_runs(x, step, s, _flat_run, _step, _tol):
                    return s                            # a real strath, not a bench
            prev = s
        return self.z_ch

    def _flat_runs(self, x, step, level, run, _step, _tol):
        """True if the rock surface stays ~level (no further descent) for `run`
        beyond x -- distinguishing the strath from a short contact bench."""
        xx = x
        for _ in range(int(run / _step)):
            xx += step
            ss = self._rock_surface(xx)
            if ss is None:
                return True
            if ss < level - _tol:                       # descends again -> a bench
                return False
        return True

    def _provenance_key(self, name):
        """The full attribute signature of a body: kind, lithology, and age.
        Two bodies are the SAME material only if all three match."""
        p = self.provenance.get(name, {})
        return (p.get("kind"), p.get("lithology"), p.get("age"))

    def _coalesce_bodies(self, _tol=1.0e-9):
        """Merge bodies that are spatially contiguous AND share every attribute
        (kind, lithology, age) into a single polygon. Distinct deposits stay
        distinct: two channel belts of different ages, or alluvium against bedrock,
        never amalgamate -- only genuinely identical material that shares a boundary
        does, so the model keeps one polygon per (attributes, connected region)
        rather than accumulating redundant congruent pieces. Contiguity requires a
        shared edge (positive-length contact), not a bare corner touch."""
        merged = True
        while merged:
            merged = False
            names = [n for n, g in self.bodies.items() if not g.is_empty]
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    if self._provenance_key(a) != self._provenance_key(b):
                        continue
                    shared = self.bodies[a].intersection(self.bodies[b])
                    if shared.is_empty or shared.length <= _tol:
                        continue                       # disjoint or corner-touch only
                    self.bodies[a] = unary_union([self.bodies[a], self.bodies[b]])
                    del self.bodies[b]
                    self.provenance.pop(b, None)
                    merged = True
                    break
                if merged:
                    break
