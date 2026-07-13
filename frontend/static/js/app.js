/**
 * HireSense AI — frontend application shell.
 *
 * Phase 2 only wires up a minimal API client and a health check ping
 * so the static frontend/backend integration is proven end-to-end
 * before any feature UI is built. Later modules add real screens
 * (upload forms, dashboard, mock interview) on top of `apiRequest`.
 */

const API_BASE_URL = "/api/v1";
let latestResumeId = null;
let latestJobDescriptionId = null;

/**
 * Thin fetch wrapper shared by every future frontend module.
 * Centralizes the base URL, JSON handling, and error-envelope
 * parsing (matching the {"error": {code, message, details}} shape
 * every backend error returns) so individual feature scripts don't
 * each reimplement fetch error handling.
 *
 * @param {string} path - path relative to API_BASE_URL, e.g. "/health"
 * @param {RequestInit} [options]
 * @returns {Promise<any>}
 */
async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  });

  const contentType = response.headers.get("content-type") || "";
  const body = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const message =
      (body && body.error && body.error.message) ||
      `Request to ${path} failed with status ${response.status}`;
    throw new Error(message);
  }

  return body;
}

async function checkApiHealth() {
  const badge = document.getElementById("api-status-badge");
  if (!badge) return;

  try {
    const data = await apiRequest("/health");
    badge.textContent = `API online (${data.environment})`;
    badge.classList.remove("bg-secondary", "bg-danger");
    badge.classList.add("bg-success");
  } catch (error) {
    badge.textContent = "API unreachable";
    badge.classList.remove("bg-secondary", "bg-success");
    badge.classList.add("bg-danger");
    console.error("Health check failed:", error);
  }
}

async function uploadResume(event) {
  event.preventDefault();

  const form = document.getElementById("resume-upload-form");
  const fileInput = document.getElementById("resume-file");
  const status = document.getElementById("upload-status");
  const resultBox = document.getElementById("upload-result");
  const extractedText = document.getElementById("extracted-text");
  const parsedSummary = document.getElementById("parsed-summary");

  if (!form || !fileInput || !status || !resultBox || !extractedText || !parsedSummary) {
    return;
  }

  const file = fileInput.files[0];
  if (!file) {
    status.innerHTML = '<div class="alert alert-warning">Please choose a PDF file.</div>';
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  status.innerHTML = '<div class="alert alert-info">Uploading…</div>';
  resultBox.style.display = "none";

  try {
    const response = await fetch(`${API_BASE_URL}/resumes/upload`, {
      method: "POST",
      body: formData,
    });

    const contentType = response.headers.get("content-type") || "";
    const body = contentType.includes("application/json")
      ? await response.json()
      : await response.text();

    if (!response.ok) {
      const message =
        (body && body.error && body.error.message) ||
        `Upload failed with status ${response.status}`;
      throw new Error(message);
    }

    status.innerHTML = '<div class="alert alert-success">Upload completed successfully.</div>';
    latestResumeId = body.resume_id;
    updateMatchButtonState();
    const parsedData = body.parsed_data || {};
    parsedSummary.innerHTML = buildParsedSummary(parsedData);
    extractedText.textContent = body.text || "";
    resultBox.style.display = "block";
  } catch (error) {
    status.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
    console.error("Resume upload failed:", error);
  }
}

function buildParsedSummary(parsedData) {
  const sections = [
    ["Name", parsedData.name],
    ["Email", parsedData.email],
    ["Phone Number", parsedData.phone_number],
    ["Skills", parsedData.skills],
    ["Education", parsedData.education],
    ["Experience", parsedData.experience],
    ["Projects", parsedData.projects],
    ["Certifications", parsedData.certifications],
  ];

  const renderedSections = sections
    .map(([label, value]) => [label, formatParsedValue(value)])
    .filter(([, value]) => Boolean(value));

  if (!renderedSections.length) {
    return '<div class="text-muted">No structured resume fields were detected.</div>';
  }

  return `
    <div class="row g-3">
      ${renderedSections
        .map(
          ([label, value]) => `
            <div class="col-md-6">
              <div class="border rounded p-3 h-100">
                <h4 class="h6 fw-bold">${escapeHtml(label)}</h4>
                <div>${value}</div>
              </div>
            </div>
          `,
        )
        .join("")}
    </div>
  `;
}

function buildJobDescriptionSummary(parsedData) {
  const sections = [
    ["Job Title", parsedData.job_title],
    ["Company Name", parsedData.company_name],
    ["Required Skills", parsedData.required_skills],
    ["Preferred Skills", parsedData.preferred_skills],
    ["Experience Required", parsedData.required_experience],
    ["Education Requirements", parsedData.education_requirements],
    ["Responsibilities", parsedData.responsibilities],
    ["Keywords", parsedData.keywords],
  ];

  const renderedSections = sections
    .map(([label, value]) => [label, formatParsedValue(value)])
    .filter(([, value]) => Boolean(value));

  if (!renderedSections.length) {
    return '<div class="text-muted">No structured job description fields were detected.</div>';
  }

  return `
    <div class="row g-3">
      ${renderedSections
        .map(
          ([label, value]) => `
            <div class="col-md-6">
              <div class="border rounded p-3 h-100">
                <h4 class="h6 fw-bold">${escapeHtml(label)}</h4>
                <div>${value}</div>
              </div>
            </div>
          `,
        )
        .join("")}
    </div>
  `;
}

function formatParsedValue(value) {
  if (Array.isArray(value)) {
    return value.map((item) => escapeHtml(String(item))).filter(Boolean).join("<br />");
  }

  if (value === null || value === undefined || value === "") {
    return "";
  }

  return escapeHtml(String(value)).replace(/\n/g, "<br />");
}

function escapeHtml(value) {
  return value.replace(/[&<>"']/g, (char) => {
    const entities = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#039;",
    };
    return entities[char];
  });
}

document.addEventListener("DOMContentLoaded", () => {
  checkApiHealth();
  const form = document.getElementById("resume-upload-form");
  if (form) {
    form.addEventListener("submit", uploadResume);
  }
  const matchButton = document.getElementById("match-button");
  if (matchButton) {
    matchButton.addEventListener("click", matchResumeToJobDescription);
  }
});

async function uploadJobDescription(event) {
  event.preventDefault();

  const form = document.getElementById("jd-upload-form");
  const fileInput = document.getElementById("jd-file");
  const status = document.getElementById("jd-status");
  const resultBox = document.getElementById("jd-result");
  const extractedText = document.getElementById("jd-extracted-text");
  const parsedSummary = document.getElementById("jd-parsed-summary");

  if (!form || !fileInput || !status || !resultBox || !extractedText || !parsedSummary) {
    return;
  }

  const file = fileInput.files[0];
  if (!file) {
    status.innerHTML = '<div class="alert alert-warning">Please choose a file.</div>';
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  status.innerHTML = '<div class="alert alert-info">Uploading…</div>';
  resultBox.style.display = "none";

  try {
    const response = await fetch(`${API_BASE_URL}/job_descriptions/upload`, {
      method: "POST",
      body: formData,
    });

    const contentType = response.headers.get("content-type") || "";
    const body = contentType.includes("application/json")
      ? await response.json()
      : await response.text();

    if (!response.ok) {
      const message =
        (body && body.error && body.error.message) ||
        `Upload failed with status ${response.status}`;
      throw new Error(message);
    }

    status.innerHTML = '<div class="alert alert-success">Job Description parsed successfully.</div>';
    latestJobDescriptionId = body.job_id;
    updateMatchButtonState();
    const parsed = body.parsed_data || {};
    parsedSummary.innerHTML = buildJobDescriptionSummary(parsed);
    extractedText.textContent = body.text || "";
    resultBox.style.display = "block";
  } catch (error) {
    status.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
    console.error("JD upload failed:", error);
  }
}

// wire JD form on DOM load
document.addEventListener("DOMContentLoaded", () => {
  const jdForm = document.getElementById("jd-upload-form");
  if (jdForm) jdForm.addEventListener("submit", uploadJobDescription);
});

function updateMatchButtonState() {
  const matchButton = document.getElementById("match-button");
  if (!matchButton) return;

  matchButton.disabled = !(latestResumeId && latestJobDescriptionId);
}

async function matchResumeToJobDescription() {
  const status = document.getElementById("match-status");
  const resultBox = document.getElementById("match-result");

  if (!status || !resultBox) return;

  if (!latestResumeId || !latestJobDescriptionId) {
    status.innerHTML = '<div class="alert alert-warning">Upload both a resume and a job description first.</div>';
    return;
  }

  status.innerHTML = '<div class="alert alert-info">Calculating match...</div>';
  resultBox.style.display = "none";

  try {
    const result = await apiRequest(
      `/matches/resumes/${latestResumeId}/job-descriptions/${latestJobDescriptionId}`,
    );
    renderMatchResult(result);
    status.innerHTML = '<div class="alert alert-success">Match calculated successfully.</div>';
    resultBox.style.display = "block";
  } catch (error) {
    status.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
    console.error("Match calculation failed:", error);
  }
}

function renderMatchResult(result) {
  const overallScore = document.getElementById("overall-score");
  const scoreBars = document.getElementById("match-score-bars");
  const missingSkills = document.getElementById("missing-skills");
  const matchedSkills = document.getElementById("matched-skills");
  const strengths = document.getElementById("match-strengths");
  const weaknesses = document.getElementById("match-weaknesses");
  const recommendations = document.getElementById("match-recommendations");

  if (!overallScore || !scoreBars || !missingSkills || !matchedSkills || !strengths || !weaknesses || !recommendations) {
    return;
  }

  overallScore.textContent = `${result.overall_score || 0}%`;
  scoreBars.innerHTML = [
    ["Skill Match", result.skill_match],
    ["Experience Match", result.experience_match],
    ["Education Match", result.education_match],
    ["Keyword Match", result.keyword_match],
  ]
    .map(([label, value]) => buildProgressBar(label, value || 0))
    .join("");

  missingSkills.innerHTML = buildPillList(result.missing_skills, "No required skills missing.");
  matchedSkills.innerHTML = buildPillList(result.matched_skills, "No matched skills detected yet.");
  strengths.innerHTML = buildBulletList(result.strengths, "No major strengths detected yet.");
  weaknesses.innerHTML = buildBulletList(result.weaknesses, "No major weaknesses detected.");
  recommendations.innerHTML = buildBulletList(result.recommendations, "No recommendations needed.");
}

function buildProgressBar(label, value) {
  const score = Math.max(0, Math.min(100, Number(value) || 0));
  return `
    <div class="mb-3">
      <div class="d-flex justify-content-between mb-1">
        <span class="fw-semibold">${escapeHtml(label)}</span>
        <span>${score}%</span>
      </div>
      <div class="progress" role="progressbar" aria-label="${escapeHtml(label)}" aria-valuenow="${score}" aria-valuemin="0" aria-valuemax="100">
        <div class="progress-bar" style="width: ${score}%"></div>
      </div>
    </div>
  `;
}

function buildPillList(items, emptyMessage) {
  if (!Array.isArray(items) || !items.length) {
    return `<div class="text-muted">${escapeHtml(emptyMessage)}</div>`;
  }

  return items
    .map((item) => `<span class="badge text-bg-light border me-2 mb-2">${escapeHtml(String(item))}</span>`)
    .join("");
}

function buildBulletList(items, emptyMessage) {
  if (!Array.isArray(items) || !items.length) {
    return `<div class="text-muted">${escapeHtml(emptyMessage)}</div>`;
  }

  return `
    <ul class="mb-0 ps-3">
      ${items.map((item) => `<li>${escapeHtml(String(item))}</li>`).join("")}
    </ul>
  `;
}
