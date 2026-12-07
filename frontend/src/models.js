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
//   secondsPerTile  for the time estimate (one window)
//   tiling          how a crop is cut into model inputs (carried out by segment.js):
//     size            window edge in voxels, the model's native input size; windows are always
//                     this size (smaller only if the dataset is)
//     stride          distance between windows; size − stride is the overlap
//     blend           "none":   each window contributes only its central stride³ core, so every
//                               kept voxel has (size − stride)/2 voxels of context on each side
//                     "linear": overlapping windows are averaged with weights that rise linearly
//                               from each window's faces to its centre (as on the model cards).
//                               Class models average the server's topOutputs (top-k classes and
//                               their probabilities); without them, they fall back to "none"
//   topOutputs      (semantic) Triton outputs with the top-k class IDs and probabilities × 255
//   input           how to preprocess a dataset for this model (carried out by preprocess.js):
//     channel         which channel to read, if the image has a channel axis (default 0)
//     resolution      voxelNm:       isotropic voxel sizes (nm) the model runs at, in order of
//                                    preference; the first one a level of the dataset has is used
//                     tolerance:     how close a level must be on every axis (default 0.02 = ±2%)
//                     otherwise:     no such level: "resample" to the closest size (default),
//                                    "nearest-level" (run on the closest level, with a warning),
//                                    or "refuse"
//                     maxAnisotropy: refuse data whose voxels are more than this many times
//                                    longer along one axis (default 3)
//     intensity       how raw values become [0, 1], by data type ("uint8", "uint16", "float32",
//                     …; "default" for the rest): { divide: n }, { range: [min, max] } or
//                     { percentiles: [p0, p1] } (the dataset's own; see INTENSITY_METHODS)
//     invert          true to flip intensities (1 − value) after scaling
import { CELLMAP_CLASSES } from "./cellmap_classes.js";

// As in training (model cards): 8-bit data / 255; 16-bit and float data clamped to the volume's
// 0.1st and 99.9th percentiles, then rescaled to [0, 1].
const MODEL_CARD_INTENSITY = { uint8: { divide: 255 }, default: { percentiles: [0.1, 99.9] } };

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
      "Voxel size": "2, 4 or 8 nm isotropic; other data is resampled to the closest",
      Input: "One channel; 8-bit / 255, other types scaled to their 0.1–99.9th percentile",
      Architecture: "DINOv3 ViT-L, 8³ patches (303 M) + UNETR decoder",
    },
    huggingface: "ai-hhmi/lmd-vitl-p8-cellmap-lvd",

    output: "labels",
    kind: "semantic",
    classes: CELLMAP_CLASSES,
    maxCrop: 512,
    secondsPerTile: 4, // 100 MB of top-3 classes and probabilities per window
    tiling: { size: 256, stride: 128, blend: "linear" },
    topOutputs: ["top_classes", "top_probs"],
    input: {
      channel: 0,
      resolution: { voxelNm: [2, 4, 8], otherwise: "resample", maxAnisotropy: 3 },
      intensity: MODEL_CARD_INTENSITY,
    },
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
      "Voxel size": "8 nm isotropic; other data is resampled",
      Input: "One channel; 8-bit / 255, other types scaled to their 0.1–99.9th percentile",
      Architecture: "DINOv3 ViT-L, 8³ patches (303 M) + UNETR decoder",
    },
    huggingface: "ai-hhmi/lmd-vitl-p8-affinity-lvd",

    output: "affinities",
    kind: "affinities",
    channels: ["x+1", "y+1", "z+1", "x+10", "y+10", "z+10"], // offsets in voxels
    maxCrop: 256,
    secondsPerTile: 10, // 200 MB response per window
    tiling: { size: 256, stride: 128, blend: "linear" },
    input: {
      channel: 0,
      resolution: { voxelNm: [8], otherwise: "resample", maxAnisotropy: 3 },
      intensity: MODEL_CARD_INTENSITY,
    },
  },
];

export const getModel = (id) => MODELS.find((m) => m.id === id);
