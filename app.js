(function () {
    const form = document.getElementById("training-form");
    if (!form) return;

    const button = document.getElementById("train-button");
    const stage = document.getElementById("status-stage");
    const percent = document.getElementById("status-percent");
    const message = document.getElementById("status-message");
    const error = document.getElementById("status-error");
    const bar = document.getElementById("progress-bar");
    const metrics = document.getElementById("live-metrics");

    function renderMetrics(values) {
        if (!values || Object.keys(values).length === 0) {
            metrics.innerHTML = "";
            return;
        }

        metrics.innerHTML = Object.entries(values).map(([key, value]) => {
            const title = key.replaceAll("_", " ")
                .replace(/\b\w/g, c => c.toUpperCase());

            const suffix = key.includes("accuracy") || key.includes("precision")
                || key.includes("recall") || key.includes("f1")
                ? "%" : "";

            return `
                <div class="metric">
                    <span>${title}</span>
                    <strong>${value}${suffix}</strong>
                </div>`;
        }).join("");
    }

    function refreshStatus() {
        fetch("/training-status")
            .then(r => r.json())
            .then(data => {
                stage.textContent = data.stage || "Idle";
                percent.textContent = `${data.percent || 0}%`;
                message.textContent = data.message || "";
                error.textContent = data.error || "";
                bar.style.width = `${data.percent || 0}%`;
                button.disabled = !!data.running;

                const healthy = document.getElementById("healthy-count");
                const infected = document.getElementById("infected-count");
                const total = document.getElementById("total-count");

                if (healthy && data.counts) healthy.textContent = data.counts.healthy;
                if (infected && data.counts) infected.textContent = data.counts.infected;
                if (total && data.counts) {
                    total.textContent = data.counts.healthy + data.counts.infected;
                }

                renderMetrics(data.metrics);

                if (data.running) {
                    setTimeout(refreshStatus, 1200);
                } else if (data.stage === "Completed") {
                    setTimeout(() => window.location.reload(), 900);
                }
            })
            .catch(() => {
                setTimeout(refreshStatus, 2000);
            });
    }

    form.addEventListener("submit", function (event) {
        event.preventDefault();
        button.disabled = true;
        error.textContent = "";

        fetch("/start-training", {
            method: "POST",
            body: new FormData(form)
        })
        .then(async response => {
            const data = await response.json();
            if (!response.ok) throw new Error(data.message || "Could not start training.");
            message.textContent = data.message;
            refreshStatus();
        })
        .catch(err => {
            error.textContent = err.message;
            button.disabled = false;
        });
    });

    if (window.trainingInitiallyRunning) {
        refreshStatus();
    }
})();
