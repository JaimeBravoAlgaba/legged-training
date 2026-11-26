import("./viewer.js").catch(error => {
    const status = document.getElementById("status");
    status.dataset.state = "error";
    status.textContent = "Visor no disponible. Instala sus dependencias con scripts/studio/bootstrap.sh. " + error.message;
});