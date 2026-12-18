const form = document.getElementById("loanForm");
const resultBox = document.getElementById("result");
const submitBtn = document.getElementById("submitBtn");

form.addEventListener("submit", async (e) => {
    e.preventDefault();
    submitBtn.disabled = true;
    submitBtn.textContent = "Analyzing...";

    const formData = new FormData(form);
    const payload = {};
    for (const [key, value] of formData.entries()) {
        payload[key] = Number(value);
    }

    try {
        const res = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });

        if (!res.ok) throw new Error("Request failed");

        const data = await res.json();
        showResult(data);
    } catch (err) {
        resultBox.className = "result rejected";
        resultBox.innerHTML = `<h2>⚠️ Error</h2><p>${err.message}</p>`;
    } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Check Eligibility";
    }
});

function showResult(data) {
    const approved = data.approved;
    resultBox.className = `result ${approved ? "approved" : "rejected"}`;

    resultBox.innerHTML = `
        <h2>${approved ? "✅ Loan Approved" : "❌ Loan Rejected"}</h2>
        <p class="prob">Approval Probability: <strong>${data.approval_probability}%</strong></p>
        <p class="prob">Model Confidence: <strong>${data.confidence}%</strong></p>
        <div class="prob-bar">
            <div class="prob-fill" style="width:${approved ? data.approval_probability : data.rejection_probability}%"></div>
        </div>
    `;
}