// The Triton models the frontend offers, and how each picks its resolution.
import { CELLMAP_CLASSES } from "./cellmap_classes.js";

export const MODELS = {
  cellmap_vitl: {
    label: "Organelles (CellMap)",
    secondsPerTile: 3,
    output: "labels",
    kind: "semantic",
    maxCrop: 512,
    classes: CELLMAP_CLASSES,
    // Trained on 2–8 nm data at each dataset's native voxel size.
    pickLevel: (levels) => levels.find((l) => Math.min(...l.nm) >= 1.8) ?? levels.at(-1),
  },
  affinity_vitl: {
    label: "Neurons (affinities)",
    secondsPerTile: 10, // 200 MB response per tile
    output: "affinities",
    kind: "instances",
    maxCrop: 256,
    // Trained on 8 nm isotropic data.
    pickLevel: (levels) => closest(levels, 8),
  },
};

function closest(levels, nm) {
  const err = (l) => Math.abs(Math.log(Math.cbrt(l.nm[0] * l.nm[1] * l.nm[2]) / nm));
  return levels.reduce((best, l) => (err(l) < err(best) ? l : best));
}
