// THE SECOND LOOK (docs/how_it_works.md; node parameter second_look): one more pair per set, in the same run of the engine. The upper
// or lower half of ONE camera pair's picture (any 224 of its 448 rows, the full width) with its rows enlarged to twice their number, where the set
// before showed the most thin things near the drone. The network finds thin things that lie nearly along the pair's baseline (wires, rails, bars
// at 5 - 45 degrees) in it that it misses in the first look; the first look of the whole field of view stays as it is.
// ncy: rows of a picture in cells of 4 (112 = 448 rows); the rows, places and grid below are the ones of 112.
//   sl_image   the look's two pictures, from the first look's own pictures (ds_sample form 32), into the last place of each half of the batch
//   sl_thin    (after ds_head) how much thin near structure every row of the four pairs shows, for the choice of the next set's place
//   sl_merge   (after sl_thin) the look's trusted readings into the first look's grid, where that has none or one that is farther by a factor of 1.3;
//              never where the first look has an uncertain reading (trust from trust_keep on) that is more than 10 % nearer
// place: int32 [3], mapped host memory, read when the kernels run: pair 0 - 3, first native row (0 - 224, a multiple of 8), 1 = merge (0: not).
// All functions return 0 on success; sl_last_error() describes the last failure. The grid is the direct form's 224 x 256 (2 native rows x 2 native
// columns per pixel; disparities in its pixels).
#pragma once
#ifdef __cplusplus
extern "C" {
#endif

const char* sl_last_error(void);

// lr: s8 cells [2 * pairs, 112, 256, 32] (stem_kernel.h), left pictures first; pairs = the camera pairs + 1
int sl_image(void* lr, const void* place, int pairs, int ncy, void* stream);

// disp fp32 [4, 224, 256], vl u8 [4, 224, 256] (the left camera sees the pixel) -> rows fp32 [4, 224, 8] (mapped host memory): the weights of the
// thin near pixels of 32 columns. Thin = nearer than its surroundings of about 4 x 4 degrees (opening with 9 x 9 pixels) by .75 pixel and 15 %, at
// a disparity of at least d_min; weight = disparity / d_full within .25 .. 1. A pixel counts if its match lies inside the picture.
int sl_thin(const void* disp, const void* vl, int ncy, float d_min, float d_full, void* rows, void* stream);

// disp, occ, conf fp32 [pairs, 224, 256], the look = the last one. Of the look's two rows per grid row the nearest trusted one (occ x conf >= trust_min)
// counts, 8 rows at an inner border do not; a reading beyond d_max (nearer than the cameras can measure) is not used.
int sl_merge(void* disp, void* occ, void* conf, const void* place, int pairs, int ncy, float trust_min, float trust_keep, float d_max, void* stream);

// (host) the next place from sl_thin's rows: of the 4 x 29 places the one with the largest sum; place[2] = 0 if there is hardly anything thin
void sl_choose(const float* rows, int ncy, int* place);

#ifdef __cplusplus
}
#endif
