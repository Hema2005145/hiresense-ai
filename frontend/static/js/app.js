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
 * Clear all stale analysis results from previous resume analyses.
 * Called when a new resume is uploaded to prevent showing old data.
 */
function _clearAnalysisResults() {
  // Hide match result box
  const matchResult = document.getElementById("match-result");
  if (matchResult) matchResult.style.display = "none";
  const matchStatus = document.getElementById("match-status");
  if (matchStatus) matchStatus.innerHTML = "";

  // Hide ATS result box
  const atsResult = document.getElementById("ats-result");
  if (atsResult) atsResult.style.display = "none";
  const atsStatus = document.getElementById("ats-status");
  if (atsStatus) atsStatus.innerHTML = "";

  // Hide ML prediction result box
  const predictResult = document.getElementById("predict-result");
  if (predictResult) predictResult.style.display = "none";
  const predictStatus = document.getElementById("predict-status");
  if (predictStatus) predictStatus.innerHTML = "";

  // Hide RAG result box
  const ragResult = document.getElementById("rag-result");
  if (ragResult) ragResult.style.display = "none";
  const ragStatus = document.getElementById("rag-status");
  if (ragStatus) ragStatus.innerHTML = "";
}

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
  // Clear any stale analysis results from previous resumes
  _clearAnalysisResults();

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
    console.log("New resume uploaded, ID:", body.resume_id);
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
  var entityMap = {
    '&': '&',
    '<': '<',
    '>': '>',
    '"': '"',
    "'": '&#039;'
  };
  return value.replace(/[&<>"']/g, function(char) {
    return entityMap[char];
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
  const atsButton = document.getElementById("ats-button");
  if (atsButton) {
    atsButton.addEventListener("click", analyzeATSResume);
  }
  const predictButton = document.getElementById("predict-button");
  if (predictButton) {
    predictButton.addEventListener("click", predictShortlisting);
  }
  const ragQueryButton = document.getElementById("rag-query-button");
  if (ragQueryButton) {
    ragQueryButton.addEventListener("click", ragQuery);
  }
  const ragInterviewButton = document.getElementById("rag-interview-button");
  if (ragInterviewButton) {
    ragInterviewButton.addEventListener("click", ragGenerateInterviewQuestions);
  }
  const ragSummaryButton = document.getElementById("rag-summary-button");
  if (ragSummaryButton) {
    ragSummaryButton.addEventListener("click", ragGenerateSummary);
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
  const atsButton = document.getElementById("ats-button");
  const predictButton = document.getElementById("predict-button");
  const ragQueryButton = document.getElementById("rag-query-button");
  const ragInterviewButton = document.getElementById("rag-interview-button");
  const ragSummaryButton = document.getElementById("rag-summary-button");
  const enabled = Boolean(latestResumeId && latestJobDescriptionId);

  if (matchButton) {
    matchButton.disabled = !enabled;
  }
  if (atsButton) {
    atsButton.disabled = !enabled;
  }
  if (predictButton) {
    predictButton.disabled = !enabled;
  }
  if (ragQueryButton) {
    ragQueryButton.disabled = !enabled;
  }
  if (ragInterviewButton) {
    ragInterviewButton.disabled = !enabled;
  }
  if (ragSummaryButton) {
    ragSummaryButton.disabled = !enabled;
  }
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
  const scoreBreakdown = document.getElementById("overall-score-breakdown");
  const missingSkills = document.getElementById("missing-skills");
  const matchedSkills = document.getElementById("matched-skills");
  const missingKeywords = document.getElementById("missing-keywords");
  const matchedKeywords = document.getElementById("matched-keywords");
  const strengths = document.getElementById("match-strengths");
  const weaknesses = document.getElementById("match-weaknesses");
  const recommendations = document.getElementById("match-recommendations");

  if (!overallScore || !scoreBars || !scoreBreakdown || !missingSkills || !matchedSkills || !missingKeywords || !matchedKeywords || !strengths || !weaknesses || !recommendations) {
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

  scoreBreakdown.innerHTML = buildScoreBreakdown(result.overall_score_breakdown);
  missingSkills.innerHTML = buildPillList(result.missing_skills, "No job skills missing.");
  matchedSkills.innerHTML = buildPillList(result.matched_skills, "No matched skills detected yet.");
  missingKeywords.innerHTML = buildPillList(result.missing_keywords, "No job keywords missing.");
  matchedKeywords.innerHTML = buildPillList(result.matched_keywords, "No matched keywords detected yet.");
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

function buildScoreBreakdown(items) {
  if (!Array.isArray(items) || !items.length) {
    return '<div class="text-muted">No score calculation available.</div>';
  }

  return `
    <div class="table-responsive">
      <table class="table table-sm align-middle mb-0">
        <thead>
          <tr>
            <th>Component</th>
            <th class="text-end">Score</th>
            <th class="text-end">Weight</th>
            <th class="text-end">Contribution</th>
          </tr>
        </thead>
        <tbody>
          ${items
            .map((item) => {
              const score = Math.max(0, Math.min(100, Number(item.score) || 0));
              const weight = Math.max(0, Math.min(1, Number(item.weight) || 0));
              const contribution = Math.max(0, Math.min(100, Number(item.contribution) || 0));
              return `
                <tr>
                  <td>${escapeHtml(String(item.label || ""))}</td>
                  <td class="text-end">${score}%</td>
                  <td class="text-end">${Math.round(weight * 100)}%</td>
                  <td class="text-end">${contribution.toFixed(2)} pts</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

async function analyzeATSResume() {
  const status = document.getElementById("ats-status");
  const resultBox = document.getElementById("ats-result");

  if (!status || !resultBox) return;

  if (!latestResumeId || !latestJobDescriptionId) {
    status.innerHTML = '<div class="alert alert-warning">Upload both a resume and a job description first.</div>';
    return;
  }

  status.innerHTML = '<div class="alert alert-info">Running ATS analysis...</div>';
  resultBox.style.display = "none";

  try {
    const result = await apiRequest("/ats/analyze", {
      method: "POST",
      body: JSON.stringify({
        resume_id: latestResumeId,
        job_id: latestJobDescriptionId,
      }),
    });
    renderATSResult(result);
    status.innerHTML = '<div class="alert alert-success">ATS analysis completed successfully.</div>';
    resultBox.style.display = "block";
  } catch (error) {
    status.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
    console.error("ATS analysis failed:", error);
  }
}

function renderATSResult(result) {
  const atsScore = document.getElementById("ats-score");
  const atsGrade = document.getElementById("ats-grade");
  const confidence = document.getElementById("ats-confidence");
  const hiringRecommendation = document.getElementById("ats-hiring-recommendation");
  const scoreBreakdown = document.getElementById("ats-score-breakdown");
  const strengths = document.getElementById("ats-strengths");
  const weaknesses = document.getElementById("ats-weaknesses");
  const missingSkills = document.getElementById("ats-missing-skills");
  const missingKeywords = document.getElementById("ats-missing-keywords");
  const recommendations = document.getElementById("ats-recommendations");

  if (!atsScore || !atsGrade || !confidence || !hiringRecommendation || !scoreBreakdown || !strengths || !weaknesses || !missingSkills || !missingKeywords || !recommendations) {
    return;
  }

  atsScore.textContent = `${result.ats_score || 0}%`;
  atsGrade.textContent = result.grade || "D";
  confidence.textContent = `${result.confidence || 0}%`;
  hiringRecommendation.textContent = result.hiring_recommendation || "Not Recommended";

  const breakdown = result.score_breakdown || {};
  scoreBreakdown.innerHTML = [
    ["Skills", breakdown.skills],
    ["Experience", breakdown.experience],
    ["Education", breakdown.education],
    ["Keyword Optimization", breakdown.keywords],
    ["Projects", breakdown.projects],
    ["Certifications", breakdown.certifications],
    ["Resume Completeness", breakdown.completeness],
  ]
    .map(([label, value]) => buildProgressBar(label, value || 0))
    .join("");

  strengths.innerHTML = buildBulletList(result.strengths, "No major strengths detected yet.");
  weaknesses.innerHTML = buildBulletList(result.weaknesses, "No major weaknesses detected.");
  missingSkills.innerHTML = buildPillList(result.missing_skills, "No ATS skills missing.");
  missingKeywords.innerHTML = buildPillList(result.missing_keywords, "No ATS keywords missing.");
  recommendations.innerHTML = buildBulletList(result.recommendations, "No recommendations needed.");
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

async function predictShortlisting() {
  const status = document.getElementById("predict-status");
  const resultBox = document.getElementById("predict-result");

  if (!status || !resultBox) return;

  if (!latestResumeId || !latestJobDescriptionId) {
    status.innerHTML = '<div class="alert alert-warning">Upload both a resume and a job description first.</div>';
    return;
  }

  status.innerHTML = '<div class="alert alert-info">Running ML prediction...</div>';
  resultBox.style.display = "none";

  try {
    const result = await apiRequest("/predict", {
      method: "POST",
      body: JSON.stringify({
        resume_id: latestResumeId,
        job_id: latestJobDescriptionId,
      }),
    });
    renderPredictionResult(result);
    status.innerHTML = '<div class="alert alert-success">Prediction completed successfully.</div>';
    resultBox.style.display = "block";
  } catch (error) {
    status.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
    console.error("Shortlisting prediction failed:", error);
  }
}

function renderPredictionResult(result) {
  const predictLabel = document.getElementById("predict-label");
  const predictProbability = document.getElementById("predict-probability");
  const predictProgressBar = document.getElementById("predict-progress-bar");

  if (!predictLabel || !predictProbability || !predictProgressBar) return;

  const isShortlisted = result.prediction === "Likely Shortlisted";
  const probability = Math.max(0, Math.min(1, Number(result.probability) || 0));
  const percent = Math.round(probability * 100);

  predictLabel.textContent = result.prediction || "—";
  predictLabel.className = isShortlisted
    ? "fs-4 fw-bold text-success"
    : "fs-4 fw-bold text-danger";

  predictProbability.textContent = `${percent}%`;

  const barColor = isShortlisted ? "bg-success" : "bg-danger";
  predictProgressBar.innerHTML = `
    <div class="progress" role="progressbar" aria-label="Shortlisting probability" aria-valuenow="${percent}" aria-valuemin="0" aria-valuemax="100">
      <div class="progress-bar ${barColor}" style="width: ${percent}%">${percent}%</div>
    </div>
  `;
}

// ═══════════════════════════════════════════════════════════════════
//  RAG (Retrieval-Augmented Generation) — AI Assistant
// ═══════════════════════════════════════════════════════════════════

async function ragQuery() {
  const status = document.getElementById("rag-status");
  const resultBox = document.getElementById("rag-result");
  const answerEl = document.getElementById("rag-answer");
  const questionInput = document.getElementById("rag-question");
  const ragQueryButton = document.getElementById("rag-query-button");

  if (!status || !resultBox || !answerEl || !questionInput) return;

  if (!latestResumeId || !latestJobDescriptionId) {
    status.innerHTML = '<div class="alert alert-warning">Upload both a resume and a job description first.</div>';
    return;
  }

  const question = questionInput.value.trim();
  if (!question) {
    status.innerHTML = '<div class="alert alert-warning">Please enter a question.</div>';
    return;
  }

  // Prevent duplicate clicks by disabling the button
  if (ragQueryButton) ragQueryButton.disabled = true;
  status.innerHTML = '<div class="alert alert-info">Retrieving context and generating answer...</div>';
  resultBox.style.display = "none";

  // Add a client-side timeout to avoid indefinite waiting
  const controller = new AbortController();
  const timeoutMs = 60000; // 60 seconds
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const result = await apiRequest("/rag/query", {
      method: "POST",
      body: JSON.stringify({
        resume_id: latestResumeId,
        job_id: latestJobDescriptionId,
        question: question,
      }),
      signal: controller.signal,
    });
    answerEl.textContent = result.answer || "No answer generated.";
    status.innerHTML = '<div class="alert alert-success">Answer generated successfully.</div>';
    resultBox.style.display = "block";
  } catch (error) {
    if (error.name === 'AbortError') {
      status.innerHTML = `<div class="alert alert-danger">Request timed out after ${timeoutMs / 1000}s.</div>`;
    } else {
      status.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
    }
    console.error("RAG query failed:", error);
  } finally {
    clearTimeout(timeoutId);
    if (ragQueryButton) ragQueryButton.disabled = false;
  }
}

async function ragGenerateInterviewQuestions() {
  const status = document.getElementById("rag-status");
  const resultBox = document.getElementById("rag-result");
  const answerEl = document.getElementById("rag-answer");

  if (!status || !resultBox || !answerEl) return;

  if (!latestResumeId || !latestJobDescriptionId) {
    status.innerHTML = '<div class="alert alert-warning">Upload both a resume and a job description first.</div>';
    return;
  }

  status.innerHTML = '<div class="alert alert-info">Generating interview questions...</div>';
  resultBox.style.display = "none";

  try {
    const result = await apiRequest("/rag/interview-questions", {
      method: "POST",
      body: JSON.stringify({
        resume_id: latestResumeId,
        job_id: latestJobDescriptionId,
      }),
    });
    answerEl.innerHTML = result.questions
      ? result.questions.replace(/\n/g, "<br />")
      : "No questions generated.";
    status.innerHTML = '<div class="alert alert-success">Interview questions generated successfully.</div>';
    resultBox.style.display = "block";
  } catch (error) {
    status.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
    console.error("RAG interview questions failed:", error);
  }
}

async function ragGenerateSummary() {
  const status = document.getElementById("rag-status");
  const resultBox = document.getElementById("rag-result");
  const answerEl = document.getElementById("rag-answer");

  if (!status || !resultBox || !answerEl) return;

  if (!latestResumeId || !latestJobDescriptionId) {
    status.innerHTML = '<div class="alert alert-warning">Upload both a resume and a job description first.</div>';
    return;
  }

  status.innerHTML = '<div class="alert alert-info">Generating candidate summary...</div>';
  resultBox.style.display = "none";

  try {
    const result = await apiRequest("/rag/summary", {
      method: "POST",
      body: JSON.stringify({
        resume_id: latestResumeId,
        job_id: latestJobDescriptionId,
      }),
    });
    answerEl.innerHTML = result.summary
      ? result.summary.replace(/\n/g, "<br />")
      : "No summary generated.";
    status.innerHTML = '<div class="alert alert-success">Summary generated successfully.</div>';
    resultBox.style.display = "block";
  } catch (error) {
    status.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
    console.error("RAG summary failed:", error);
  }
}