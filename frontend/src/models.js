// The models the page offers, in dropdown order. Everything about a model is defined here.
//
// Shown to the user:
//   id           Triton model name (model_repository/<id>/)
//   name         label in the dropdown and title of the info card
//   layerPrefix  default layer names: <layerPrefix>_1, <layerPrefix>_2, …
//   description  paragraphs of the info card
//   details      label → value rows of the info card
//   huggingface  Hugging Face repo id; the info card links to its model card
//
// How it runs:
//   output          name of the Triton output tensor
//   kind            "semantic": one class ID per voxel → label image in labels/<name>, with
//                     class names in Neuroglancer
//                   "affinities": several channels per voxel → image in predictions/<name>,
//                     channels 0–2 shown as RGB
//   classes         (semantic) label value → [name, description], used for segment names
//   channels        (affinities) one name per output channel, in output order
//   maxCrop         largest crop edge in voxels
//   secondsPerTile  for the time estimate (one 256³ tile)
//   pickLevel       chooses the resolution level from the image's levels (each has .nm)
//   supportedNm     isotropic voxel sizes (nm) the model is meant for; any other voxel size at
//                   the chosen level shows a warning in the Region step
import { CELLMAP_CLASSES } from "./cellmap_classes.js";

const SUPPORTED_NM = [1, 2, 4, 8];

export const MODELS = [
  {
    id: "cellmap_vitl",
    name: "Organelles (FIB-SEM only)",
    layerPrefix: "organelles",
    description: [
      "Semantic segmentation of organelles in volume EM. Every voxel gets one of the 75 classes " +
        "of the CellMap Segmentation Challenge label scheme, such as mitochondrial membrane and " +
        "lumen, ER, Golgi, vesicles, nuclear envelope and chromatin.",
      "A DINOv3 ViT-L encoder, further pre-trained with SimMIM on LMD, fine-tuned end to end " +
        "with a UNETR decoder on 226 annotated crops from 22 CellMap volumes, each at its native " +
        "voxel size.",
    ],
    details: {
      Output: "One CellMap class per voxel; class names show in Neuroglancer",
      "Voxel size": "The data's own, 2–8 nm (uses the finest level of at least 2 nm)",
      Input: "One channel; 8-bit data divided by 255",
      Architecture: "DINOv3 ViT-L, 8³ patches (303 M) + UNETR decoder",
    },
    huggingface: "ai-hhmi/lmd-vitl-p8-cellmap-lvd",

    output: "labels",
    kind: "semantic",
    classes: CELLMAP_CLASSES,
    maxCrop: 512,
    secondsPerTile: 3,
    pickLevel: (levels) => levels.find((l) => Math.min(...l.nm) >= 1.8) ?? levels.at(-1),
    supportedNm: SUPPORTED_NM,
  },
  {
    id: "affinity_vitl",
    name: "Neurons (EM & ExM)",
    layerPrefix: "affinities",
    description: [
      "Neuron segmentation in 3D electron and expansion microscopy at 8 nm. For each voxel the " +
        "model predicts the probability that it belongs to the same neuron as its neighbours " +
        "1 and 10 voxels away along x, y and z.",
      "The page saves all 6 affinities and shows the three nearest-neighbour ones as colour: " +
        "x red, y green, z blue. Bright areas are cell interiors; dark lines are boundaries. " +
        "Turning affinities into neurons (e.g. with a mutex watershed, as on the model card) is " +
        "left to downstream tools.",
      "The same DINOv3 ViT-L encoder, fine-tuned with a UNETR decoder on 41 labelled EM and ExM " +
        "volumes (mouse, zebrafish, fly and zebra finch).",
    ],
    details: {
      Output: "6 affinity channels (0–255); x, y, z at 1 voxel shown as RGB",
      "Voxel size": "8 nm isotropic (uses the closest level)",
      Input: "One channel; 8-bit data divided by 255",
      Architecture: "DINOv3 ViT-L, 8³ patches (303 M) + UNETR decoder",
    },
    huggingface: "ai-hhmi/lmd-vitl-p8-affinity-lvd",

    output: "affinities",
    kind: "affinities",
    channels: ["x+1", "y+1", "z+1", "x+10", "y+10", "z+10"], // offsets in voxels
    maxCrop: 256,
    secondsPerTile: 10, // 200 MB response per tile
    pickLevel: (levels) => closest(levels, 8),
    supportedNm: SUPPORTED_NM,
  },
];

export const getModel = (id) => MODELS.find((m) => m.id === id);

/** True if a voxel size (nm per axis) is isotropic and one of the model's supported sizes (±2%). */
export function voxelSizeSupported(model, nm) {
  return model.supportedNm.some((s) => nm.every((v) => Math.abs(v - s) <= 0.02 * s));
}

function closest(levels, nm) {
  const err = (l) => Math.abs(Math.log(Math.cbrt(l.nm[0] * l.nm[1] * l.nm[2]) / nm));
  return levels.reduce((best, l) => (err(l) < err(best) ? l : best));
}
