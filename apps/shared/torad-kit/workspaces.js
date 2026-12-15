// The combined server mounts workspaces one level below the launcher.
// Standalone servers and offline files have no sibling API endpoints.
(() => {
  const standalone = ["/", "/index.html"].includes(location.pathname);
  const home = standalone ? "./" : "../index.html";
  const links = [
    ["Queue", "run-monitor"],
    ["3-trace", "trace-path-card"],
    ["Faraday 3D", "faraday-observatory"],
    ["Influence", "influence-observatory"],
  ];
  window.Workspaces = {
    home,
    links: standalone || location.protocol === "file:" ? [] :
      links.map(([label, path]) => ({label, href: "../" + path + "/"})),
  };
})();
