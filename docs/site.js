/* Shared by every page. The control panel runs the study on the owner's laptop
   (through Start.bat), so on the public site its links are hidden. */
(function () {
  const local = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname) || location.protocol === "file:";
  if (local) return;
  const hide = () => document.querySelectorAll('a[href="control.html"]').forEach((a) => a.remove());
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", hide); else hide();
})();
