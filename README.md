# fruit-instance-segmentation

Find and label every apple and orange in one photo, with classical computer
vision only: OpenCV + numpy, CPU, no training, no pretrained weights.

The point of the task is a method that also works on a product that appears
tomorrow, with no labels and no time to train. So nothing here knows what an
apple is. The pipeline learns the table colour from the photo itself, finds
the objects, measures them, and groups them by colour.

## Install and run

```bash
pip install opencv-python numpy

python find_objects.py photo.jpg                 # one photo
python find_objects.py photos/ --out out         # every photo in a folder
```

Flags: `--out DIR` (default `out`), `--no-debug` (skip the stage images).

Outputs:

```
out/
  photo_final.jpg          labelled result
  photo_debug/01_mask.png  foreground mask (stage 1)
  photo_debug/01_dist.png  distance-from-table map before Otsu
  photo_debug/02_markers.png  distance-transform peaks (stage 2)
  photo_debug/03_final.jpg copy of the result
  summary.csv              per-photo class counts + runtime in ms
```

Console prints a feature table per region (area, circularity, aspect,
solidity, mean Lab, hue, keep/reject), the chosen colour-group count `k`, the
silhouette score, the counts and the runtime.

## Approach: search -> split -> describe -> match

1. **Search (foreground).** The table is visible on all four edges, so the
   border band is a free sample of "not fruit". Take the median Lab colour of
   that band, compute each pixel's distance from it, threshold with Otsu, then
   open/close. Chroma (a, b) counts more than lightness (L), and a pixel that
   is only darker than the table with the table's own chroma is treated as
   shadow. That keeps soft shadows out of the mask.
2. **Split.** Distance transform of the mask peaks once per round object.
   Local maxima with a minimum separation give one marker per fruit, so small
   and large fruit both get a marker. Marker-controlled watershed cuts the
   shared boundary between touching fruit.
3. **Describe.** Per region: mean Lab a/b, circular mean hue, area,
   circularity `4*pi*A/P^2`, aspect ratio from the min-area rectangle, and
   solidity (area / convex hull area). Regions that are too small, too
   elongated or too non-convex are rejected.
4. **Match.** The accepted regions are grouped by (a, b) with k-means. `k` is
   chosen automatically between 1 and 4 by silhouette score; if the best score
   is low, everything falls back to one group. The clustering has no class
   names. A separate 10-line function turns a group's mean hue into a word
   ("red", "orange", "yellow", ...), and the image is labelled `red #1`,
   `orange #2` and so on, with a per-class count.
5. **Label.** Contours, `name #n` text, counts on a black strip, saved as
   `<name>_final.jpg`.

Why it is light: one resize to 960 px wide, one Otsu, one distance transform,
one watershed, and k-means on a handful of 2-D points. No convolutions, no
model file, no GPU.

## Runtime

Measured on this machine (CPU only, long side capped at 960 px, end to end
including image load, debug PNGs and the output JPEG): 270-450 ms per real
photo (660 ms for the crowded basket), 180-240 ms per synthetic one. No
single stage dominates: foreground
~40 ms, peaks ~15 ms, watershed ~20 ms, descriptors ~25 ms, k-means under
2 ms. Lower `max_width` to 640 if you need more headroom on a weak board; the
parameters are fractions, so they still apply.

## Parameters

Every parameter is in `CONFIG` at the top of `find_objects.py`. The ones you
will actually touch:

| Symptom | Parameter |
| --- | --- |
| Shadow leaks into the mask | raise `shadow_chroma_max`, or lower `dist_weights[0]` (L) |
| Table texture / border noise leaks in | raise `otsu_safety`, raise `morph_frac` |
| Fruit is clipped / holes in fruit (glare) | lower `otsu_safety`, keep `fill_holes` |
| Two fruit found as one | lower `peak_prominence`, lower `peak_sep_ratio` |
| One fruit found twice | raise `peak_sep_ratio`, raise `dt_smooth_sigma` |
| A whole fruit is lost (mask has it, result does not) | raise `marker_frac` |
| A fruit is cut into two pieces | lower `marker_frac` |
| Border shows more than the table (plate rim, cloth) | raise `border_clusters` |
| A real fruit is rejected | lower `min_circularity`, `min_solidity`, raise `max_aspect` |
| Two colours merged into one group | lower `min_silhouette` is NOT the fix: check the a/b columns in the feature table first |
| Too many colour groups | raise `min_silhouette` |

## Failure cases

Known limits of this method, with the stage that breaks:

1. **Fruit touching so hard that the crease is lit away.** The mask becomes one
   blob, the distance transform has one broad peak, and only one instance is
   found. Fix: better light (a crease shadow is your friend), or lower
   `peak_min_dist_frac`.
2. **Strong specular highlight on a fruit.** Glare is near-white, so it looks
   like the background and punches a hole in the mask. Small holes are filled;
   a large one changes the shape and can fail the circularity test.
3. **Very dark table with dark fruit** (e.g. red apples on dark wood). The
   lightness difference is small and the shadow rule may delete fruit pixels.
   Lower `shadow_chroma_max` and check `01_mask.png`.
4. **Table colour close to a fruit colour** (orange on a terracotta table).
   Otsu splits at the wrong place. Add top light or use a different surface.
5. **Same-colour apples of different varieties** (red and green apples) work,
   because colour grouping is data-driven, but two very similar reds will
   form one class - by design, since colour is the only cue used.
6. **Fruit cut off by the image edge.** It has no closed contour and a bad
   circularity, so it is usually rejected. Keep the table visible on all four
   edges.
7. **More than ~15 fruit, or fruit much smaller than the border texture.**
   Peaks get close together and the minimum separation starts merging them.
8. **A non-fruit object on the table** (a knife, a hand) is treated as fruit if
   it is compact, convex and round-ish. There is no semantic model to say
   otherwise.
9. **Background that is not visible on all four edges.** The border sample then
   contains fruit, the learned background is wrong, and the mask fails. This is
   the assumption the whole method rests on.

## Test images

Four free-licence photos are in `photos/`, with different layouts and light.
The images are resized to a 1920 px long side; the originals and the full
credit line are on the linked page.

| File | What it tests | Licence / credit |
| --- | --- | --- |
| `wood_table_scale_fruit_ccby.jpg` | plain wooden table, 5 apples + 2 lemons + 1 pear, soft light, some fruit touching | CC BY 2.0, "Fruit surrounds a digital scale on a wooden table showing apples lemons and oranges", [Commons](https://commons.wikimedia.org/wiki/File:Fruit_surrounds_a_digital_scale_on_a_wooden_table_showing_apples_lemons_and_oranges.jpg) |
| `basket_apples_pears_oranges_ccbysa.jpg` | crowded basket, every fruit touches, hard side light | CC BY-SA 2.0, "Apples, Pears, Oranges", [Commons](https://commons.wikimedia.org/wiki/File:Apples,_Pears,_Oranges.jpg) |
| `plate_hans_braxmeier_cc0.jpg` | red plate, strong light, deep shadows, red fruit on a red surface | CC0, Hans Braxmeier, [Commons](https://commons.wikimedia.org/wiki/File:Fruit-49740_bananas_apples_tangerines_-_Hans_Braxmeier.jpg) |
| `wood_table_apples_dish_ccby.jpg` | fruit in a dish, busy garden background, table not plain | CC BY 2.0, "Apples in dish with sliced orange on wooden table in nature", [Commons](https://commons.wikimedia.org/wiki/File:Apples_in_dish_with_sliced_orange_on_wooden_table_in_nature.jpg) |

Results on these four (console counts):

| Photo | Fruit in the photo | Found | Comment |
| --- | --- | --- | --- |
| wooden table + scale | 8 | 8 | all instances found and labelled |
| crowded basket | ~9 | 5 | touching fruit merge; some patches pass as fruit |
| red plate | ~12 | 11 | many labels sit on parts of fruit, not whole fruit |
| apples in a dish | 5 | 7 | table is not plain, the dish rim and leaves add regions |

What the real photos showed, and what was changed because of it:

1. **A whole fruit came back as "background".** The mask had it, the console
table did not. Cause: a one-pixel watershed marker loses the flood against the
background marker. Fix: each marker is now a small disk, and mask pixels the
watershed sends back to background are handed to the nearest label instead of
being dropped. This is the change that took the wooden-table photo from 4 to
8 instances.
2. **The border is not always one colour.** On the red plate and the basket the
border band is plate rim plus gaps. The background model now learns up to
`border_clusters` border colours and uses the nearest one per pixel.
3. **The shadow rule ate the dark side of fruit.** It is now checked against
the main border colour instead of the per-pixel nearest one, so a dark red
apple on a dark red plate is not treated as a shadow of the plate.

Still open on real photos: fruit whose colour is close to the surface
(yellow-green apples on tan wood are the hardest case in these four) is only
partly masked, which then breaks the shape filters.

## Note on the write-up

Write the approach paragraph and the "what I tried and what broke" story in
your own words. The section above is a factual description of this code, not a
submission text.
