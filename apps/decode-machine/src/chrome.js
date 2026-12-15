// Vite packages the same runtime and local fonts for both entry points.
import "../../shared/torad-kit/tokens.css";
import "../../shared/torad-kit/components/bundle.css";
import "../../shared/torad-kit/react-globals.js";
import "../../shared/torad-kit/components/bundle.js";

const h = window.React.createElement;
const T = window.Torad;
const base = import.meta.env.BASE_URL;
const home = document.querySelector(".identity");
window.ReactDOM.createRoot(home).render(h(T.Wordmark, {href: base}));

const teaching = document.querySelector(".teaching-link");
if (teaching) {
  window.ReactDOM.createRoot(teaching).render(
    h(T.TextLink, {href: base + "teaching.html"}, "Teaching example")
  );
}
