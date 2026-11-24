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
   of the newest camera: the camera of the newest view that has one. Views
   without a camera position are kept with any viewpoint, and all views are kept
   when none has a camera. Views from two known viewpoints are never kept
   together, also when the newest view has no camera.
2. Group each kept view with the views whose centres lie within `spot_distance`
   (0.04 m) of its own.
3. Take the newest view whose group has at least `spot_views` (3) views. If no
   group is that large, take the largest group, the newest on a tie.
4. Downsample that group's points, keep their largest cluster and box it with the
   same upright box as before.

The cloud is what matches the next detection, so it must hold where the object is
now and nothing between the places it stood. A movable track's cloud is therefore
the object's geometry since it last came to rest where it is. Three cloud rules
keep it so:

- **Forget the place it left.** A move shows when one localization sees the object
  at two places. Take the views from the spot's viewpoint that are not in the spot,
  and group them as in step 2. The object moved when the spot has at least
  `spot_views` (3) views and one of these groups meets four conditions:

    - It has at least `spot_views` views too.
    - Its newest view is older than the spot's oldest. Two groups whose views
      alternate are two objects side by side, not one object that moved.
    - Its points and the spot's points fill horizontal boxes that do not overlap.
      Groups that overlap are drift, a nudge, or two partial views of one large
      object.
    - Its newest view came at most `move_gap_s` (10 s) before the spot's oldest.
      A robot that comes back to the same pose later carries another localization,
      which can put a still object a spot away from where the last visit saw it.

    Then the track keeps the move's arrival, in memory only: the time of the
    spot's oldest view, the viewpoint that saw the move, and the spot's views.
    The recent views keep only the views since the arrival, from any viewpoint,
    so a stray view of the old place cannot bring it back into the box later. A
    merge with another track keeps the newest views of both, which can be older
    than the arrival, and the settle drops those. The cloud waits. It keeps the
    old place until the move settles: the spot comes from the arrival's
    viewpoint, has at least `spot_views` views, is not apart from the spot of
    the arrival, and its newest view comes `settle_s` (5 s) after the arrival.
    Then the cloud is rebuilt from the recent views since the arrival that are
    not apart from the spot, and the old place is forgotten, with any stray view
    of it during the wait. Views from another viewpoint since the arrival that
    its localization puts apart from the spot are dropped too. A person who
    lifts a bottle to look at it and puts it straight back, or a hand that lifts
    it and sets it down again, does so within a few seconds. The old place still
    matches when it comes back, so it stays one track.

    Only the viewpoint that saw the move settles it. A view from another
    viewpoint, a lone stray view, or a later spot elsewhere never does: each
    could forget a place the object never left. The exception is an unknown
    viewpoint (no recent view has a camera position), which shares every
    viewpoint: any viewpoint settles a move seen from an unknown viewpoint, and a
    spot from an unknown viewpoint settles any move. The node's intake always
    gives a camera position, so only a direct caller of the memory meets it. A
    move seen again replaces the arrival, and starts the wait again from the
    newest spot. When the arrival's viewpoint sees the object at an agreed spot
    apart from the arrival's, with no move, the arrival is dropped and the cloud
    keeps every place, as when no move is seen. That is a bottle put back, or
    set down elsewhere, more than `move_gap_s` after the move. The arrival has
    no time bound: its viewpoint settles it whenever it sees the object at the
    arrival's spot. When two tracks merge, the merged track keeps the arrival of
    either, the newer when both have one, and the older one's viewpoint can no
    longer settle its move. Views from different viewpoints never start or
    settle a forgetting, because their localizations can differ by more than a
    move: a still object seen while the robot drives keeps every view in its
    cloud. A settle by the arrival's viewpoint can still drop their views since
    the arrival, as above.

- **Keep the spot.** The cloud takes in the spot's points again before it is
  denoised, and keeps them and the clusters they touch. So the box always stands
  in the cloud, also when the spot goes back to views an earlier denoising dropped.
- **Match by points.** A movable track matches a detection by its points alone,
  without the share of the two boxes in common. A cloud that a move nobody saw
  left at two places would otherwise match by the empty space between them, take
  in a second object set down there, or swallow a stored object it surrounds.

An anchor keeps the box of its whole cloud and its box match, and a fixed track the
box it was seeded with. `recent_views:=0` on the node restores the old box, cloud and
match for every track. `move_gap_s` and `settle_s` are fields of `MergeConfig`, as
`spot_views` and `spot_distance` are, and not node parameters. The replay overrides
them with `--set`. `MergeConfig` refuses a negative or non-finite value of either:
a negative or NaN `move_gap_s`, or a NaN `settle_s`, would turn forgetting off
without a word. 0 is allowed: a `move_gap_s` of 0 never sees a move, and a
`settle_s` of 0 forgets the place left at the upkeep that sees the move.

The thresholds come from the robot's own store, with the camera still: a still
object's centre lay within 0.006 m of the median of its five previous detections
in 90% of detections, and within 0.023 m in 99%. Detections of one object came
about 0.46 s apart (median), so three agreeing detections move the box in about
1.4 s. `move_gap_s` is not measured. A hand carries a bottle to a new place in a few
seconds, and a robot that drives away and comes back to the same pose takes longer
than 10 s. `settle_s` is not measured either. It is longer than a look at a bottle
in the hand, and short enough that a bottle set down somewhere new soon forgets
where it stood.

**Consequences**

- A moved object's box follows it once three detections from one viewpoint agree.
  One stray mask does not move it. A new viewpoint moves it at once, because its
  views do not mix with the old viewpoint's.
- A box from one viewpoint holds only the side that faces the camera. Its depth is
  short, and its centre lies toward the camera by up to half the object's depth,
  about 0.02 m for a bottle.
- After a move seen from one viewpoint, and `settle_s` at the new place seen from
  the same viewpoint, the cloud holds only the new place.
  `/walkie_database/objects/cloud` and `get_object` with `include_cloud` show only
  it. A second bottle set down where the first one stood is another object once the
  first has moved out of `match_distance` of it and stood `settle_s` at its new
  place. Before then, it joins the first, as a bottle put straight back does.
- A move that no single viewpoint saw is not told from drift: the robot looked
  away, or came back from elsewhere. The cloud then keeps both places. Matching by
  points keeps the space between them out of the match, but a second object set
  down at the old place joins the track.
- The move is seen only when an upkeep still finds `spot_views` views of the old
  place among the `recent_views` newest, beside the agreed new spot. With upkeep
  every 2 s and detections every 0.46 s or 0.40 s, a bottle set straight down 0.12 m
  away was seen to move at every one of 20 upkeep phases. Faster detections, or
  views of the object on its way, push the old place's views out sooner, and then
  it depends on when upkeep runs. Detections every 0.30 s missed the move at 5 of
  the 20 phases. A carry seen for 1, 2 or 3 detections missed it at 1, 6 or 11, and
  one seen for 5 detections at every phase. A missed move keeps both places in the
  cloud, as a move no single viewpoint saw does. An upkeep sees a set-down move only
  between the new spot's third detection and its eighth: with `recent_views` 10 and
  `spot_views` 3, at most seven new detections leave three of the old place. At one
  detection of the object per array every 0.46 s, that is 2.3 s, so `merge_period_s`
  up to about 2.3 s sees every such move. Upkeep every 2.5, 3 or 4 s missed it at 1,
  3 or 5 of 12 phases. Two detections of the object in one array, as two masks of one
  bottle, fill the recent views twice as fast: upkeep every 2 s then missed the move
  at 6 of 12 phases, and every 1 s at 1.
- A correction of the localization's heading while the robot stands still can
  count as a move. It shifts the camera by less than `viewpoint_distance`, but an
  object 2 m out by more than its own width. The cloud then keeps only the views
  since, in the corrected localization. A smaller correction keeps both places. So
  does one that shifts the camera further, since its views come from another
  viewpoint.
- A movable object no longer matches a partial view by the box around its cloud.
  Point overlap within `match_distance` covers a small object's partial views. A
  large object keeps the sides that other viewpoints saw, so a view from behind
  still meets its cloud.
- An object moved further than `match_distance` from its cloud still becomes a new
  track. The old track, once confirmed, stays `present` where it was until clear
  views of its empty place turn it `missing`
  ([Missing from view](/architecture/object-memory.md#missing-from-view)).
- The recent views and a waiting move's arrival are not stored, so neither
  survives a restart. A track loaded from the store keeps its stored box until a
  new detection joins it. It forgets its stored place only once one viewpoint has
  seen it at both places since the restart, and it has stood `settle_s` at the new
  one. A restart while a move waits for `settle_s` loses the move, and the cloud
  keeps the place left. Storing the arrival would need a schema change for a wait
  of five seconds.
- With drift, a box reported in the map lies where the newest view puts it, not
  where the object is. A client that drives back to an object after the
  localization has changed should look again first.
- On the `chula-drive-01` replay with the furniture seeded, the boxes of movable
  objects shrank to the objects' size (a water bottle's from 0.30 by 0.21 m to 0.07
  by 0.05 m). Five centres moved 0.05 to 0.11 m toward where the drifted last views
  put them, 0.15 to 0.20 m from the truth, so the replay's score, which matches an
  object within 0.15 m of its true centre, fell from 10 to 5 of 12 objects found.
  The `on` relations stayed the same but one: the mug on the coffee table now lies
  1 cm outside the table's outline. The three cloud rules change none of this: the
  replay gives the same 21 objects, boxes and relations with them as without them.
  Without the seed, the replay gives the same score, 23 confirmed tracks and
  relations with `settle_s` 5 as with `settle_s` 0, which forgets at once.

The three cloud rules accept eleven costs. Each one is a strict expected failure:
the last in `tests/test_object_memory_persistence.py`, the others in
`tests/test_object_memory_fusion.py`. Only the first four come from the rules. The other
seven fail with the rule from before them too, kept in
`tests/fixtures/object_memory_0b6177d.py`, and the rules do not fix them:

- A still bottle whose localization drifts round a ring of 0.2 m, and then returns
  inside it, becomes two tracks. A view at the ring's centre lies beyond
  `match_distance` of every point, and the box no longer matches it.
- A bottle held aside, or set down elsewhere, for longer than `settle_s` in front of
  a still camera, and then put straight back, becomes two tracks when its place lies
  beyond `match_distance` of where it was held. Its cloud forgot that place.
- A bottle held aside in front of a still camera, and put straight back unseen as
  the robot leaves, becomes two tracks when the robot comes back to the same pose
  more than `move_gap_s` later and that visit's localization puts the bottle where
  it was held. The waiting move has no time bound, so that visit settles it, and the
  cloud forgets the place the bottle stands. Once the localization corrects, the
  bottle there starts a second track. Bounding the wait by `move_gap_s` would also
  stop a real move from settling when the robot looks away from the spot for longer
  than `move_gap_s` during the wait, and both cases are rare.
- A settle drops the views another viewpoint had of the object since the arrival
  when its localization puts them apart from the settled spot, so that viewpoint's
  next view can start a second track. In the test, a second stop 0.4 m from the
  first, whose localization puts the bottle 0.22 m off, sees it twice during the
  wait. Keeping those views would take more than the settle's filter: 0.22 m from
  the spot, they are a cluster of their own, which the denoising drops unless it
  holds them as it holds the spot.
- When two tracks that each wait on a move merge, the merged track keeps only the
  newer move. When the older came from another viewpoint, that viewpoint never
  settles its own move, and the place it saw the bottle leave stays in the cloud
  until the newer move settles, as before this decision. It needs two waiting
  moves from different viewpoints to merge, and keeping a place is the safe
  direction.
- A second bottle set down where a moved one stood, before the moved one has stood
  `settle_s` at its new place, joins it, as before this decision. Without embeddings
  it cannot be told from the first bottle put straight back.
- A bottle picked up and set down more than `move_gap_s` later keeps its old place
  in its cloud, as before this decision.
- A bottle carried in view to a new place, and seen five times in the hand, keeps
  its old place in its cloud, as before this decision. The carry pushes the old
  place out of the recent views before any upkeep sees it beside the new spot.
- A second bottle set down where a moved one stood, 0.15 m from it, joins it when
  neither has an embedding, also once the moved one has stood `settle_s` at its new
  place, as before this decision. A quarter of its points lie within
  `match_distance` of the cloud, and with the same label that is enough.
- A bottle moved in front of two cameras that take turns, further apart than
  `viewpoint_distance`, keeps its old place in its cloud, as before this decision.
  The two share the `recent_views` (10) newest detections, so neither holds
  `spot_views` (3) of both places at once, and no move is seen.
- A restart while a move waits for `settle_s` keeps the place left in the cloud, as
  before this decision. The arrival and the recent views are in memory only.

**Follow-ups**

Every design considered for the cloud rules had these, and none is fixed here:

- A stray detection 0.08 to 0.12 m beside the object, from a new viewpoint, moves
  the box at once, since a new viewpoint's views do not mix with the old ones.
- After a carry, or while the localization slides, the spot can take in views from
  either side of the change. The box then comes out 0.083 to 0.095 m wide, too wide
  for the hand, for about 9 detections.
- When the spot's oldest view leaves the recent views, the spot can lose its
  agreement, and the box jumps to the largest group left.
- A move seen only from new viewpoints is never seen, so the cloud keeps every place
  the object stood.

**See also:** [Object memory: upkeep](/architecture/object-memory.md#5-upkeep),
[ADR-0025](/architecture/decisions/0025-merge-by-overlap-and-label.md),
[ADR-0028](/architecture/decisions/0028-seeded-anchors-own-their-box.md)
<!-- --8<-- [end:body] -->
