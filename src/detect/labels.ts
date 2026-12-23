export type Group = "vehicle" | "person" | "cycle" | "animal" | "signal" | "obstacle";
export interface Label { name: string; group: Group }

/** COCO classes that matter on a road. Everything else the model knows (chairs, pizza...) is discarded. */
export const ROAD: Readonly<Record<number, Label>> = {
  0: { name: "person", group: "person" },
  1: { name: "bicycle", group: "cycle" },
  2: { name: "car", group: "vehicle" },
  3: { name: "motorcycle", group: "cycle" },
  5: { name: "bus", group: "vehicle" },
  6: { name: "train", group: "vehicle" },
  7: { name: "truck", group: "vehicle" },
  9: { name: "traffic light", group: "signal" },
  10: { name: "fire hydrant", group: "obstacle" },
  11: { name: "stop sign", group: "signal" },
  14: { name: "bird", group: "animal" }, 15: { name: "cat", group: "animal" }, 16: { name: "dog", group: "animal" },
  17: { name: "horse", group: "animal" }, 18: { name: "sheep", group: "animal" }, 19: { name: "cow", group: "animal" },
  20: { name: "elephant", group: "animal" }, 21: { name: "bear", group: "animal" }, 22: { name: "zebra", group: "animal" }, 23: { name: "giraffe", group: "animal" },
};
