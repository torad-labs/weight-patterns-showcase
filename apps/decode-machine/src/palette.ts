// Babylon and SVG take paint values, not CSS expressions. Use the Day page
// with the lighter instrument pigments for the weights, trays and wait marks.
import tokens from "../../shared/torad-kit/tokens.json";

function palette(theme: "day" | "temple") {
  return Object.fromEntries(tokens.color.tokens.flatMap(({name, value}) =>
    typeof value === "string" ? [] : [[name, value[theme]]]));
}

export const day = palette("day");
export const temple = palette("temple");
