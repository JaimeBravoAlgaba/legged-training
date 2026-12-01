// Report static module loading errors without dynamically importing the viewer.
window.addEventListener("error", event => {
    const status = document.getElementById("status");
    if (status.dataset.state !== "loading") return;
    if (event.target?.id === "viewer-module" || event instanceof ErrorEvent) {
        status.dataset.state = "error";
        status.textContent = "No se pudo iniciar el visor 3D. " +
            (event.message || "Consulta la consola del navegador y comprueba las dependencias con scripts/studio/bootstrap.sh.");
    }
}, true);
