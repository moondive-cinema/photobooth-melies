// Design guideline §3 — colors

export const THEME = "#ff75A3";

export const BG_PRIMARY = "#111";
export const BG_PANEL = "#161616";
export const BG_SECTION = "#1a1a1a";
export const BG_HOVER = "#252525";
export const BORDER = "#222";
export const BORDER_SOFT = "#2a2a2a";

export const TEXT_LIGHT = "#ddd";
export const TEXT_MUTED = "#888";
export const TEXT_DIM = "#555";

export const WHITE_ANCHOR = "#FFD24A";
export const BLACK_ANCHOR = "#4ADCFF";
export const MID_ANCHOR = "#B89AFF";

export const SUCCESS = "#4ADC8E";
export const WARNING = "#F0A030";
export const ERROR = "#FF5C5C";

export const CLIP_OVERLAY = "rgba(255, 92, 92, 0.45)";
export const SAT_OVERLAY = "rgba(217, 70, 239, 0.35)";

export const ANCHOR_COLORS = {
  white: WHITE_ANCHOR,
  black: BLACK_ANCHOR,
  mid_gray: MID_ANCHOR,
};

export const ZOOM_STEPS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0];
export const ZOOM_MIN = 0.1;
export const ZOOM_MAX = 8.0;

export const PATCH_RADIUS_MIN = 10;
export const PATCH_RADIUS_MAX = 80;
export const PATCH_RADIUS_DEFAULT = 30;

export const SCHEMA_VERSION = "1.6.0";

// localStorage keys
export const LS_BG_FOLDER = "label_app:bg_folder";
export const LS_PATCH_RADIUS = "label_app:patch_radius";
export const LS_PATCH_MODE = "label_app:patch_mode";
