// The way of a key (topic "way"): raylib knows at once, the program at the
// next begin().
(() => {
  const at = id => document.getElementById(id);
  let held = false, frame = 1, right = false;
  const show = say => {
    at("w-lib").textContent = held;
    at("w-keys").textContent = right;
    at("w-want").textContent = want;
    at("w-say").textContent = say;
    at("key").setAttribute("aria-pressed", held);
    at("key").textContent = held ? "Let go of the key" : "Hold the right arrow key";
  };
  let want = "Way.Left";
  document.addEventListener("click", e => {
    const id = e.target.id;
    if (id == "key") {
      held = !held;
      show(held == right ? `Frame ${frame}. The program did not notice anything.`
        : `Frame ${frame}. raylib knows, the program does not yet.`);
    } else if (id == "frame") {
      frame++;
      const was = want;
      right = held;
      if (right) want = "Way.Right";
      show(`Frame ${frame}. begin() has asked raylib. ` + (want != was ? "Now Pac-Man wants to go right."
        : right ? "The key is still down." : want == "Way.Right" ? "The key is up. Pac-Man still wants to go right, until another key is pressed." : "The key is not down."));
    }
  });
})();
