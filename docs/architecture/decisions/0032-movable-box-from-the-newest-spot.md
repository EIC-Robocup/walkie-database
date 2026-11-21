# ADR-0032: A movable object's box is measured on its newest spot

<!-- --8<-- [start:body] -->
**Status:** Proposed · **Date:** 2026-11-21

**Context**

A movable track's box was the box of its whole merged cloud, as an anchor's is.
Every view that ever joined the track widened it. On the robot, a bottle that a
person moved twice in front of the still camera stayed one track over 2463
detections. Its box came out 0.38 by 0.27 by 0.23 m, with its centre 0.077 m from
where the bottle stood. `pick_object` refused it as too wide for the 0.078 m hand,
so the robot could not pick the bottle in front of it.

The whole-cloud box had been kept on purpose. On the `chula-drive-01` replay, where
the simulated localization drifted by about 0.2 m late in the drive, the last views
of an object lay further from the truth than the first ones. A box of every view
covered more of the true footprint than a box of the last views did.

That argument holds for a map that reports where an object is. It does not hold
for a grasp. The robot aims a grasp from its pose at that moment, and that pose
carries the same localization as the newest view. A box built from old views is
in the frame of a localization the robot no longer has.

**Decision**

A movable track that is not fixed keeps its `recent_views` (10) newest detections in
memory: each one's time, centre, camera position and downsampled points. At each
upkeep, its box is measured on its newest spot:

1. Keep the recent views whose camera stood within `viewpoint_distance` (0.05 m)
   of the newest view's camera. Views without a camera position are kept, and
   all of them when the newest view has none.
2. Group each kept view with the views whose centres lie within `spot_distance`
   (0.04 m) of its own.
3. Take the newest view whose group has at least `spot_views` (3) views. If no
   group is that large, take the largest group, the newest on a tie.
4. Downsample that group's points, keep their largest cluster and box it with the
   same upright box as before.

The track's whole cloud still decides matching, so a moved object stays one track
while it stays within `match_distance` of its cloud. At the same upkeep, the cloud
keeps the cluster the spot lies in as well as its largest cluster, so the box never
stands apart from the cloud that matches the next detection. An anchor keeps the box
of its whole cloud, and a fixed track the box it was seeded with. `recent_views:=0`
on the node restores the old box for every track.

The thresholds come from the robot's own store, with the camera still: a still
object's centre lay within 0.006 m of the median of its five previous detections
in 90% of detections, and within 0.023 m in 99%. Detections of one object came
about 0.46 s apart (median), so three agreeing detections move the box in about
1.4 s.

**Consequences**

- A moved object's box follows it once three detections from one viewpoint agree.
  One stray mask does not move it. A new viewpoint moves it at once, because its
  views do not mix with the old viewpoint's.
- A box from one viewpoint holds only the side that faces the camera. Its depth is
  short, and its centre lies toward the camera by up to half the object's depth,
  about 0.02 m for a bottle.
- The cloud and the box can disagree after a move: the cloud keeps an old place
  besides the new one, and `/walkie_database/objects/cloud` and `get_object` with
  `include_cloud` show both.
- An object moved further than `match_distance` from its cloud still becomes a new
  track. The old track, once confirmed, stays where it was: only an unconfirmed
  track ages out.
- The recent views are not stored. A track loaded from the store keeps its stored
  box until a new detection joins it.
- With drift, a box reported in the map lies where the newest view puts it, not
  where the object is. A client that drives back to an object after the
  localization has changed should look again first.
- On the `chula-drive-01` replay with the furniture seeded, the boxes of movable
  objects shrank to the objects' size (a water bottle's from 0.30 by 0.21 m to 0.07
  by 0.05 m). Five centres moved 0.05 to 0.11 m toward where the drifted last views
  put them, 0.15 to 0.20 m from the truth, so the replay's score, which matches an
  object within 0.15 m of its true centre, fell from 10 to 5 of 12 objects found.
  The `on` relations stayed the same but one: the mug on the coffee table now lies
  1 cm outside the table's outline.

**See also:** [Object memory: upkeep](/architecture/object-memory.md#5-upkeep),
[ADR-0025](/architecture/decisions/0025-merge-by-overlap-and-label.md),
[ADR-0028](/architecture/decisions/0028-seeded-anchors-own-their-box.md)
<!-- --8<-- [end:body] -->
