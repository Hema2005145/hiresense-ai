/**
 * HireSense AI — frontend application shell.
 *
 * Static dashboard client for resume screening, model comparison,
 * candidate predictions, and the recruitment assistant.
 */

const API_BASE_URL = "/api/v1";
let latestResumeId = null;
let latestCandidateName = null;
let latestPredictionRequest = 0;
let latestJobDescriptionId = null;
let latestAssessmentScore = null;
let latestAssessmentSkillScores = null;
let loadedColleges = [];
let modelComparisonReport = null;
let comparisonModelAvailability = new Set();
let legacyRandomForestAvailable = false;
const comparisonCharts = {};

/**
 * Clear all stale analysis results from previous resume analyses.
 * Called when a new resume is uploaded to prevent showing old data.
 */
function _clearAnalysisResults() {
  latestPredictionRequest += 1;
  latestAssessmentScore = null;
  latestAssessmentSkillScores = null;
  latestCandidateName = null;

  // Hide match result box
  const matchResult = document.getElementById("match-result");
  if (matchResult) matchResult.style.display = "none";
  const matchStatus = document.getElementById("match-status");
  if (matchStatus) matchStatus.innerHTML = "";

  // Hide Assessment boxes
  const assessmentContainer = document.getElementById("assessment-container");
  if (assessmentContainer) assessmentContainer.style.display = "none";
  const assessmentResult = document.getElementById("assessment-result");
  if (assessmentResult) assessmentResult.style.display = "none";
  const assessmentStatus = document.getElementById("assessment-status");
  if (assessmentStatus) assessmentStatus.innerHTML = "";
  const startAssessmentBtn = document.getElementById("start-assessment-button");
  if (startAssessmentBtn) startAssessmentBtn.disabled = true;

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
  const explanationDetails = document.getElementById("candidate-explanation-details");
  if (explanationDetails) explanationDetails.style.display = "none";
  const explanationStatus = document.getElementById("candidate-explanation-status");
  if (explanationStatus) explanationStatus.textContent = "";
  const explanationSummary = document.getElementById("candidate-explanation-summary");
  if (explanationSummary) explanationSummary.textContent = "";
  const contributionRows = document.getElementById("candidate-contribution-rows");
  if (contributionRows) contributionRows.innerHTML = "";
  const waterfall = document.getElementById("candidate-waterfall-plot");
  if (waterfall) waterfall.removeAttribute("src");
  const narrative = document.getElementById("candidate-explanation-narrative");
  if (narrative) narrative.textContent = "";
  const metadata = document.getElementById("candidate-explanation-metadata");
  if (metadata) metadata.innerHTML = "";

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
  latestResumeId = null;
  updateMatchButtonState();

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
    latestCandidateName = parsedData.name || body.filename || "Candidate";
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
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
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
  const startAssessmentBtn = document.getElementById("start-assessment-button");
  if (startAssessmentBtn) {
    startAssessmentBtn.addEventListener("click", startSkillAssessment);
  }
  const assessmentForm = document.getElementById("assessment-form");
  if (assessmentForm) {
    assessmentForm.addEventListener("submit", submitSkillAssessment);
  }
  const atsButton = document.getElementById("ats-button");
  if (atsButton) {
    atsButton.addEventListener("click", analyzeATSResume);
  }
  const predictButton = document.getElementById("predict-button");
  if (predictButton) {
    predictButton.addEventListener("click", predictShortlisting);
  }
  const predictionModelSelect = document.getElementById("prediction-model-select");
  const comparisonModelSelect = document.getElementById("comparison-model-select");
  if (predictionModelSelect && comparisonModelSelect) {
    predictionModelSelect.addEventListener("change", () => {
      comparisonModelSelect.value = predictionModelSelect.value;
      renderSelectedModelAnalysis();
      if (latestResumeId && latestJobDescriptionId) predictShortlisting();
    });
    comparisonModelSelect.addEventListener("change", () => {
      predictionModelSelect.value = comparisonModelSelect.value;
      renderSelectedModelAnalysis();
      if (latestResumeId && latestJobDescriptionId) predictShortlisting();
    });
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
  loadColleges();
  loadModelComparison();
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
    const startAssessmentBtn = document.getElementById("start-assessment-button");
    if (startAssessmentBtn) {
      startAssessmentBtn.disabled = false;
    }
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

  const requestId = ++latestPredictionRequest;
  const candidateId = latestResumeId;
  const modelName = document.getElementById("prediction-model-select")?.value || "random_forest";
  status.innerHTML = '<div class="alert alert-info">Running prediction and candidate-level SHAP explanation...</div>';
  resultBox.style.display = "none";
  const explanationStatus = document.getElementById("candidate-explanation-status");
  if (explanationStatus) explanationStatus.textContent = "";

  try {
    const requestBody = {
      resume_id: candidateId,
      job_id: latestJobDescriptionId,
      assessment_score: latestAssessmentScore,
      assessment_skill_scores: latestAssessmentSkillScores,
      include_explanation: true,
    };
    if (comparisonModelAvailability.has(modelName) || !legacyRandomForestAvailable) {
      requestBody.model_name = modelName;
    }
    const result = await apiRequest("/predict", {
      method: "POST",
      body: JSON.stringify(requestBody),
    });
    if (requestId !== latestPredictionRequest || candidateId !== latestResumeId) return;
    renderPredictionResult(result);
    status.innerHTML = result.explanation
      ? '<div class="alert alert-success">Prediction and individual SHAP explanation generated successfully.</div>'
      : '<div class="alert alert-warning">Prediction completed, but the API did not return a candidate-level SHAP explanation.</div>';
    resultBox.style.display = "block";
  } catch (error) {
    if (requestId !== latestPredictionRequest || candidateId !== latestResumeId) return;
    status.innerHTML = `<div class="alert alert-danger">${error.message}</div>`;
    console.error("Shortlisting prediction failed:", error);
  }
}

function renderPredictionResult(result) {
  const predictLabel = document.getElementById("predict-label");
  const predictProbability = document.getElementById("predict-probability");
  const predictProgressBar = document.getElementById("predict-progress-bar");
  const metricsElement = document.getElementById("predict-model-metrics");
  const explanationStatus = document.getElementById("candidate-explanation-status");
  const explanationDetails = document.getElementById("candidate-explanation-details");
  const explanationSummary = document.getElementById("candidate-explanation-summary");
  const metadata = document.getElementById("candidate-explanation-metadata");
  const waterfall = document.getElementById("candidate-waterfall-plot");
  const contributionRows = document.getElementById("candidate-contribution-rows");
  const narrative = document.getElementById("candidate-explanation-narrative");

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
  let assessmentNote = "";
  if (result.assessment_score !== null && result.assessment_score !== undefined) {
    assessmentNote = `
      <div class="mt-3 p-2 bg-light rounded border text-muted small">
        <strong>Skill Assessment Integrated:</strong> Candidate scored <strong>${result.assessment_score}%</strong> on the skill questionnaire, which was factored into this ML prediction.
      </div>
    `;
  }

  predictProgressBar.innerHTML = `
    <div class="progress" role="progressbar" aria-label="Shortlisting probability" aria-valuenow="${percent}" aria-valuemin="0" aria-valuemax="100">
      <div class="progress-bar ${barColor}" style="width: ${percent}%">${percent}%</div>
    </div>
    ${assessmentNote}
  `;

  if (metricsElement) {
    const metrics = result.model_metrics || {};
    const metricSummary = [
      Number.isFinite(metrics.accuracy) ? `holdout accuracy ${(metrics.accuracy * 100).toFixed(1)}%` : null,
      Number.isFinite(metrics.f1_score) ? `F1 ${(metrics.f1_score * 100).toFixed(1)}%` : null,
      Number.isFinite(metrics.roc_auc) ? `ROC-AUC ${metrics.roc_auc.toFixed(3)}` : null,
      Number.isFinite(metrics.brier_score) ? `Brier ${metrics.brier_score.toFixed(3)}` : null,
    ].filter(Boolean);
    metricsElement.textContent = `Model: ${result.model_name || "Random Forest"}${metricSummary.length ? ` — ${metricSummary.join(", ")}` : ""}`;
  }
  if (!result.explanation) {
    if (explanationStatus) {
      explanationStatus.innerHTML = '<div class="alert alert-warning">No candidate-level explanation was returned. Check that the selected model and SHAP background artifacts are available.</div>';
    }
    if (explanationDetails) explanationDetails.style.display = "none";
    return;
  }

  const explanation = result.explanation;
  const candidateName = result.candidate_name || latestCandidateName || "Candidate";
  const candidateId = result.candidate_id || latestResumeId || "Unavailable";
  const modelName = result.model_name || "random_forest";
  const contributionList = explanation.feature_contributions || [];
  const explanationPercent = Math.round(Number(explanation.final_output ?? probability) * 100);

  if (explanationStatus) explanationStatus.textContent = "";
  if (explanationDetails) explanationDetails.style.display = "block";
  if (explanationSummary) {
    explanationSummary.textContent =
      `${candidateName} (${candidateId}) — ${modelName.replaceAll("_", " ")} — ${result.prediction} — ${explanationPercent}% shortlisting probability`;
  }
  if (metadata) {
    metadata.innerHTML = [
      ["Candidate", candidateName],
      ["Resume ID", candidateId],
      ["Selected model", modelName.replaceAll("_", " ")],
      ["Prediction", result.prediction],
      ["Shortlisting probability", `${explanationPercent}%`],
      ["SHAP method", explanation.method],
      ["Base value (probability)", Number(explanation.base_value).toFixed(6)],
      ["Final model output", Number(explanation.final_output).toFixed(6)],
    ].map(([label, value]) => `
      <div><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(String(value))}</dd></div>
    `).join("");
  }
  if (waterfall) {
    if (typeof explanation.waterfall_plot === "string" &&
        explanation.waterfall_plot.startsWith("data:image/png;base64,")) {
      waterfall.src = explanation.waterfall_plot;
      waterfall.alt = `SHAP waterfall plot for ${candidateName} using ${modelName}`;
    } else {
      waterfall.removeAttribute("src");
    }
  }
  if (contributionRows) {
    contributionRows.innerHTML = contributionList.map((item) => {
      const value = Number(item.shap_value);
      const impact = value > 0 ? "Positive" : value < 0 ? "Negative" : "Neutral";
      const impactClass = value > 0
        ? "hs-contribution-positive"
        : value < 0 ? "hs-contribution-negative" : "";
      return `<tr>
        <th scope="row">${escapeHtml(item.feature_label || item.feature_name)}</th>
        <td>${Number(item.feature_value).toLocaleString(undefined, { maximumFractionDigits: 3 })}</td>
        <td class="${impactClass}">${value >= 0 ? "+" : ""}${value.toFixed(6)}</td>
        <td class="${impactClass}">${impact}</td>
      </tr>`;
    }).join("");
  }
  if (narrative) narrative.textContent = explanation.summary || "";
}

async function loadModelComparison() {
  const status = document.getElementById("comparison-status");
  const limitation = document.getElementById("comparison-limitation");
  if (!status || !limitation) return;
  status.textContent = "Loading trained model comparison…";

  try {
    const catalog = await apiRequest("/models");
    comparisonModelAvailability = new Set(
      (catalog.models || []).filter((model) => model.available).map((model) => model.name),
    );
    legacyRandomForestAvailable = Boolean(catalog.legacy_random_forest_available);
    updateModelAvailability();
    const report = await apiRequest("/models/comparison");
    modelComparisonReport = report;

    renderComparisonTable(report);
    renderComparisonCharts(report);
    renderSelectedModelAnalysis();
    const themeObserver = new MutationObserver(() => {
      renderComparisonCharts(modelComparisonReport);
      renderSelectedModelAnalysis();
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });
    const experiment = report.experiment || {};
    status.textContent = `${experiment.train_samples} training and ${experiment.test_samples} held-out samples · ${experiment.n_features} shared features · stratified split (seed ${experiment.random_state}).`;
    if (experiment.synthetic_data_limitation) {
      limitation.textContent = experiment.synthetic_data_limitation;
      limitation.style.display = "block";
    }
  } catch (error) {
    status.textContent = legacyRandomForestAvailable
      ? `Model comparison unavailable: ${error.message} The legacy Random Forest prediction remains available. Train comparison models with python -m app.ml.model_comparison.`
      : `Model comparison unavailable: ${error.message}`;
    console.error("Model comparison load failed:", error);
  }
}

function updateModelAvailability() {
  ["prediction-model-select", "comparison-model-select"].forEach((id) => {
    const select = document.getElementById(id);
    if (!select) return;
    Array.from(select.options).forEach((option) => {
      const legacyModel = option.value === "random_forest" && legacyRandomForestAvailable;
      option.disabled = !comparisonModelAvailability.has(option.value) && !legacyModel;
    });
    if (select.selectedOptions[0]?.disabled) {
      const firstAvailable = Array.from(select.options).find((option) => !option.disabled);
      if (firstAvailable) select.value = firstAvailable.value;
    }
  });
}

function renderComparisonTable(report) {
  const body = document.getElementById("comparison-metrics-body");
  if (!body) return;
  const labels = {
    random_forest: "Random Forest",
    xgboost: "XGBoost",
    lightgbm: "LightGBM",
    catboost: "CatBoost",
    svm: "SVM",
  };
  body.innerHTML = Object.entries(report.models || {}).map(([name, metrics]) => {
    const cv = metrics.cross_validation?.f1 || {};
    return `<tr>
      <th scope="row">${labels[name] || escapeHtml(name)}</th>
      <td>${(metrics.accuracy * 100).toFixed(1)}%</td>
      <td>${(metrics.precision * 100).toFixed(1)}%</td>
      <td>${(metrics.recall * 100).toFixed(1)}%</td>
      <td>${(metrics.f1_score * 100).toFixed(1)}%</td>
      <td>${metrics.roc_auc.toFixed(3)}</td>
      <td>${metrics.brier_score.toFixed(3)}</td>
      <td>${Number(cv.mean).toFixed(3)} ± ${Number(cv.std).toFixed(3)}</td>
    </tr>`;
  }).join("");
}

function comparisonChartColors() {
  const style = getComputedStyle(document.documentElement);
  return {
    text: style.getPropertyValue("--text-muted").trim() || "#6b7280",
    grid: style.getPropertyValue("--border").trim() || "#e2e6ea",
  };
}

function drawComparisonChart(id, config) {
  if (typeof Chart === "undefined") return;
  const canvas = document.getElementById(id);
  if (!canvas) return;
  if (comparisonCharts[id]) comparisonCharts[id].destroy();
  const colors = comparisonChartColors();
  config.options = {
    responsive: true,
    maintainAspectRatio: false,
    ...config.options,
    plugins: {
      legend: { labels: { color: colors.text } },
      ...config.options?.plugins,
    },
    scales: config.options?.scales
      ? Object.fromEntries(Object.entries(config.options.scales).map(([key, value]) => [
        key,
        { ticks: { color: colors.text }, grid: { color: colors.grid }, ...value },
      ]))
      : undefined,
  };
  comparisonCharts[id] = new Chart(canvas, config);
}

function renderComparisonCharts(report) {
  const models = report.models || {};
  const names = Object.keys(models);
  const labels = names.map((name) => ({
    random_forest: "Random Forest",
    xgboost: "XGBoost",
    lightgbm: "LightGBM",
    catboost: "CatBoost",
    svm: "SVM",
  }[name] || name));
  const palette = ["#4f6ef2", "#19a974", "#f5a623", "#a855f7", "#ef476f"];
  drawComparisonChart("accuracy-chart", {
    type: "bar",
    data: { labels, datasets: [{ label: "Accuracy", data: names.map((name) => models[name].accuracy), backgroundColor: palette }] },
    options: { scales: { y: { min: 0, max: 1 } } },
  });
  drawComparisonChart("prf1-chart", {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Precision", data: names.map((name) => models[name].precision), backgroundColor: "#4f6ef2" },
        { label: "Recall", data: names.map((name) => models[name].recall), backgroundColor: "#19a974" },
        { label: "F1-score", data: names.map((name) => models[name].f1_score), backgroundColor: "#f5a623" },
      ],
    },
    options: { scales: { y: { min: 0, max: 1 } } },
  });
  drawComparisonChart("roc-chart", {
    type: "scatter",
    data: {
      datasets: names.map((name, index) => ({
        label: `${labels[index]} (AUC ${models[name].roc_auc.toFixed(3)})`,
        data: models[name].roc_curve.false_positive_rate.map((x, i) => ({
          x, y: models[name].roc_curve.true_positive_rate[i],
        })),
        showLine: true,
        pointRadius: 0,
        borderColor: palette[index],
        borderWidth: 2,
      })),
    },
    options: {
      scales: { x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False positive rate" } },
        y: { min: 0, max: 1, title: { display: true, text: "True positive rate" } } },
    },
  });
}

function renderSelectedModelAnalysis() {
  if (!modelComparisonReport) return;
  const modelName = document.getElementById("comparison-model-select")?.value || "random_forest";
  const metrics = modelComparisonReport.models?.[modelName];
  if (!metrics) return;
  const confusion = document.getElementById("comparison-confusion-matrix");
  if (confusion) {
    const matrix = metrics.confusion_matrix;
    confusion.innerHTML = `
      <table class="table table-bordered table-sm text-center mb-0">
        <thead><tr><th></th><th>Predicted: Not shortlisted</th><th>Predicted: Shortlisted</th></tr></thead>
        <tbody>
          <tr><th>Actual: Not shortlisted</th><td>${matrix[0][0]}</td><td>${matrix[0][1]}</td></tr>
          <tr><th>Actual: Shortlisted</th><td>${matrix[1][0]}</td><td>${matrix[1][1]}</td></tr>
        </tbody>
      </table>
    `;
  }
  const importance = metrics.shap_feature_importance || [];
  drawComparisonChart("feature-importance-chart", {
    type: "bar",
    data: {
      labels: importance.map((item) => item.feature).reverse(),
      datasets: [{
        label: "Mean absolute SHAP value",
        data: importance.map((item) => item.mean_absolute_shap).reverse(),
        backgroundColor: "#4f6ef2",
      }],
    },
    options: { indexAxis: "y", plugins: { legend: { display: false } } },
  });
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

// ═══════════════════════════════════════════════════════════════════
//  College Selection & Preconfigured JDs
// ═══════════════════════════════════════════════════════════════════

async function loadColleges() {
  const collegeSelect = document.getElementById("college-select");
  if (!collegeSelect) return;

  try {
    const colleges = await apiRequest("/assessment/colleges");
    loadedColleges = colleges || [];

    collegeSelect.innerHTML = '<option value="">-- Choose a College or upload custom JD below --</option>';
    loadedColleges.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.job_id;
      opt.textContent = `${c.name} — Required: ${c.required_skills.join(", ")}`;
      collegeSelect.appendChild(opt);
    });

    collegeSelect.addEventListener("change", (e) => {
      const selectedId = e.target.value;
      const hint = document.getElementById("college-skills-hint");
      if (!selectedId) {
        if (hint) hint.textContent = "";
        return;
      }
      const college = loadedColleges.find((c) => c.job_id === selectedId);
      if (!college) return;

      latestJobDescriptionId = college.job_id;
      if (hint) {
        hint.textContent = `Selected: ${college.name} | Role: ${college.job_title} | Required Skills: ${college.required_skills.join(", ")}`;
      }

      const parsedSummary = document.getElementById("jd-parsed-summary");
      const extractedText = document.getElementById("jd-extracted-text");
      const resultBox = document.getElementById("jd-result");

      if (parsedSummary) parsedSummary.innerHTML = buildJobDescriptionSummary(college.parsed_data || {});
      if (extractedText) extractedText.textContent = college.text || "";
      if (resultBox) resultBox.style.display = "block";

      updateMatchButtonState();
    });
  } catch (error) {
    console.error("Failed to load colleges:", error);
  }
}

// ═══════════════════════════════════════════════════════════════════
//  Skill-Based Assessment
// ═══════════════════════════════════════════════════════════════════

async function startSkillAssessment() {
  const status = document.getElementById("assessment-status");
  const container = document.getElementById("assessment-container");
  const resultBox = document.getElementById("assessment-result");
  const qListEl = document.getElementById("assessment-questions-list");
  const skillsBadge = document.getElementById("assessment-skills-badge");

  if (!status || !container || !resultBox || !qListEl) return;

  if (!latestResumeId || !latestJobDescriptionId) {
    status.innerHTML = '<div class="alert alert-warning">Please upload and match a resume and job description first.</div>';
    return;
  }

  status.innerHTML = '<div class="alert alert-info">Preparing skill questionnaire tailored to required skills...</div>';
  container.style.display = "none";
  resultBox.style.display = "none";

  try {
    const data = await apiRequest(
      `/assessment/questions?job_id=${latestJobDescriptionId}&resume_id=${latestResumeId}`
    );

    if (!data.questions || data.questions.length === 0) {
      status.innerHTML = '<div class="alert alert-warning">No questions found for the required skills.</div>';
      return;
    }

    if (skillsBadge) {
      skillsBadge.innerHTML = `<span class="fw-semibold">Assessed Skills:</span> ` +
        data.target_skills.map((s) => `<span class="badge bg-secondary me-1">${escapeHtml(s)}</span>`).join("");
    }

    qListEl.innerHTML = data.questions.map((q, idx) => `
      <div class="card mb-3 border-light shadow-sm">
        <div class="card-body">
          <div class="d-flex justify-content-between align-items-center mb-2">
            <span class="badge bg-info text-dark">${escapeHtml(q.skill)}</span>
            <span class="badge bg-light text-muted border">${escapeHtml(q.difficulty)}</span>
          </div>
          <p class="fw-semibold mb-3">Q${idx + 1}. ${escapeHtml(q.question)}</p>
          <div class="d-flex flex-column gap-2">
            ${q.options.map((opt, optIdx) => `
              <div class="form-check">
                <input class="form-check-input" type="radio" name="q_${q.id}" id="q_${q.id}_${optIdx}" value="${escapeHtml(opt)}" required>
                <label class="form-check-label" for="q_${q.id}_${optIdx}">
                  ${escapeHtml(opt)}
                </label>
              </div>
            `).join("")}
          </div>
        </div>
      </div>
    `).join("");

    status.innerHTML = '';
    container.style.display = "block";
    container.scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    status.innerHTML = `<div class="alert alert-danger">${escapeHtml(error.message)}</div>`;
    console.error("Failed to load assessment questions:", error);
  }
}

async function submitSkillAssessment(event) {
  event.preventDefault();

  const status = document.getElementById("assessment-status");
  const container = document.getElementById("assessment-container");
  const resultBox = document.getElementById("assessment-result");
  const scoreBadge = document.getElementById("overall-assessment-score-badge");
  const summaryStats = document.getElementById("assessment-summary-stats");
  const skillBreakdown = document.getElementById("skill-scores-breakdown");
  const form = document.getElementById("assessment-form");

  if (!status || !container || !resultBox || !form) return;

  const formData = new FormData(form);
  const answers = {};
  for (const [key, value] of formData.entries()) {
    if (key.startsWith("q_")) {
      const qId = key.substring(2);
      answers[qId] = value;
    }
  }

  status.innerHTML = '<div class="alert alert-info">Evaluating assessment answers...</div>';

  try {
    const result = await apiRequest("/assessment/evaluate", {
      method: "POST",
      body: JSON.stringify({
        job_id: latestJobDescriptionId,
        resume_id: latestResumeId,
        answers: answers,
      }),
    });

    latestAssessmentScore = result.overall_score;
    latestAssessmentSkillScores = Object.fromEntries(
      Object.entries(result.skill_scores || {}).map(([skill, stats]) => [
        skill,
        Number(stats.percentage || 0),
      ]),
    );

    status.innerHTML = '<div class="alert alert-success">Assessment submitted and evaluated successfully!</div>';
    container.style.display = "none";

    if (scoreBadge) {
      scoreBadge.textContent = `${result.overall_score}%`;
    }
    if (summaryStats) {
      summaryStats.innerHTML = `<strong>Result:</strong> ${result.correct_answers} of ${result.total_questions} questions correct (${result.overall_score}%)`;
    }

    if (skillBreakdown) {
      skillBreakdown.innerHTML = Object.entries(result.skill_scores).map(([skill, stats]) => {
        const pct = stats.percentage || 0;
        const color = pct >= 70 ? "bg-success" : (pct >= 40 ? "bg-warning" : "bg-danger");
        return `
          <div class="col-md-6">
            <div class="border rounded p-3 h-100 bg-light">
              <div class="d-flex justify-content-between align-items-center mb-1">
                <span class="fw-bold">${escapeHtml(skill)}</span>
                <span class="badge ${color}">${stats.correct}/${stats.total} (${pct}%)</span>
              </div>
              <div class="progress" style="height: 6px;">
                <div class="progress-bar ${color}" style="width: ${pct}%"></div>
              </div>
            </div>
          </div>
        `;
      }).join("");
    }

    resultBox.style.display = "block";
    resultBox.scrollIntoView({ behavior: "smooth" });

    // Enable predict button and highlight it
    const predictButton = document.getElementById("predict-button");
    if (predictButton) {
      predictButton.disabled = false;
    }
  } catch (error) {
    status.innerHTML = `<div class="alert alert-danger">${escapeHtml(error.message)}</div>`;
    console.error("Assessment evaluation failed:", error);
  }
}
