/* HealthAI SPA Frontend Logic (Vanilla JS + Chart.js + html2pdf.js) */
(() => {
  "use strict";

  const TOKEN_KEY = "healthai_token";
  const DISEASE_LABELS = {
    Cardiovascular: "Tim mạch",
    Diabetes: "Tiểu đường Type 2",
    CKD: "Thận mạn (CKD)",
  };
  const TIER_MAP = {
    Low: { label: "An toàn", badge: "badge-safe", cls: "tier-low" },
    Medium: { label: "Vùng xám lâm sàng", badge: "badge-warn", cls: "tier-medium" },
    High: { label: "Nguy cơ cao", badge: "badge-danger", cls: "tier-high" },
  };
  const TAB_TITLES = {
    "tab-dashboard": ["Tổng quan sức khỏe", "Theo dõi đa chiều nguy cơ Tim mạch · Tiểu đường · Thận mạn"],
    "tab-assess": ["Đánh giá nguy cơ ML", "Quy trình 3 bước nhập chỉ số lâm sàng và chạy mô hình calibrated"],
    "tab-xai": ["Giải thích AI & What-If", "Phân tích TreeSHAP, Hiệu ứng Domino và Mô phỏng kịch bản nghịch đảo"],
    "tab-profile": ["Hồ sơ sức khỏe", "Quản lý thông tin nền, nhân trắc học BMI WPRO và lối sống"],
    "tab-history": ["Lịch sử & Xuất Báo cáo PDF", "Tra cứu toàn bộ các kỳ đo và xuất phiếu báo cáo y tế chuẩn hóa"],
    "tab-admin-overview": ["Giám sát Mô hình & KPIs", "Độ đo tập Test độc lập và Kiểm toán Công bằng (Fairness Audit)"],
    "tab-admin-triage": ["Điều chỉnh Ngưỡng kép", "Hiệu chỉnh t_low / t_high trên tập Validation và xem Confusion Matrix"],
    "tab-admin-users": ["Quản lý Tài khoản", "Theo dõi, khóa/mở khóa và phân quyền người dùng hệ thống"],
  };

  const state = {
    token: localStorage.getItem(TOKEN_KEY) || null,
    user: null,
    profile: null,
    indicators: [],
    indicatorsByCode: {},
    assessments: [],
    selectedAssessmentId: null,
    selectedDisease: "Cardiovascular",
    mlDetailsByAssessment: {},
    adminModels: [],
    adminOverview: null,
    adminUsers: [],
    charts: {
      trend: null,
      shap: null,
      whatIf: null,
      adminTradeoff: null,
    },
  };

  // ---------------- Utilities ----------------
  function esc(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 4200);
  }

  async function apiFetch(path, options = {}) {
    const headers = Object.assign({ "Content-Type": "application/json" }, options.headers || {});
    if (state.token) {
      headers.Authorization = `Bearer ${state.token}`;
    }
    const res = await fetch(path, { ...options, headers });
    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }
    if (!res.ok) {
      const msg = (data && (data.detail || data.message)) || `Lỗi HTTP ${res.status}`;
      if (res.status === 401 && path !== "/api/auth/login" && path !== "/api/auth/register") {
        logout(false);
      }
      throw new Error(msg);
    }
    return data;
  }

  function formatDateVN(isoStr) {
    if (!isoStr) return "-";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return isoStr.slice(0, 10);
    return d.toLocaleDateString("vi-VN", { year: "numeric", month: "2-digit", day: "2-digit" });
  }

  function classifyBmiWproClient(bmi) {
    if (!bmi || !Number.isFinite(bmi)) return null;
    if (bmi < 18.5) return "Gầy";
    if (bmi < 23.0) return "Bình thường";
    if (bmi < 25.0) return "Thừa cân nhẹ";
    if (bmi < 30.0) return "Tiền béo phì";
    return "Béo phì";
  }

  function computeEgfrCkdEpi2021(creatinineUmol, age, gender) {
    if (!creatinineUmol || creatinineUmol <= 0) return null;
    const scr = creatinineUmol / 88.4;
    const isFemale = String(gender || "").toLowerCase() === "female";
    const kappa = isFemale ? 0.7 : 0.9;
    const alpha = isFemale ? -0.241 : -0.302;
    const sexFactor = isFemale ? 1.012 : 1.0;
    const ratio = scr / kappa;
    const val =
      142.0 *
      Math.pow(Math.min(ratio, 1.0), alpha) *
      Math.pow(Math.max(ratio, 1.0), -1.2) *
      Math.pow(0.9938, age || 40) *
      sexFactor;
    return Math.round(val * 100) / 100;
  }

  // ---------------- Auth & Navigation ----------------
  function switchAuthTab(mode) {
    document.querySelectorAll(".auth-tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.authTab === mode);
    });
    document.getElementById("login-form").classList.toggle("hidden", mode !== "login");
    document.getElementById("register-form").classList.toggle("hidden", mode !== "register");
  }

  function activateTab(tabId) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabId);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === tabId);
    });
    const [title, sub] = TAB_TITLES[tabId] || ["HealthAI", ""];
    document.getElementById("page-title").textContent = title;
    document.getElementById("page-subtitle").textContent = sub;
    document.getElementById("sidebar").classList.remove("open");

    if (tabId === "tab-xai") {
      renderXaiView();
    } else if (tabId === "tab-assess") {
      setStepperStep(1);
      renderStep1Summary();
    }
  }

  function logout(notify = true) {
    state.token = null;
    state.user = null;
    state.profile = null;
    state.assessments = [];
    localStorage.removeItem(TOKEN_KEY);
    document.getElementById("app-shell").classList.add("hidden");
    document.getElementById("auth-view").classList.remove("hidden");
    if (notify) showToast("Đã đăng xuất khỏi hệ thống.", "info");
  }

  async function bootstrapSession() {
    if (!state.token) {
      logout(false);
      return;
    }
    try {
      const me = await apiFetch("/api/auth/me");
      state.user = me;
      await enterPortal();
    } catch {
      logout(false);
    }
  }

  async function enterPortal() {
    document.getElementById("auth-view").classList.add("hidden");
    document.getElementById("app-shell").classList.remove("hidden");

    document.getElementById("user-display-name").textContent = state.user.full_name;
    document.getElementById("user-display-email").textContent = state.user.email;
    document.getElementById("user-avatar").textContent = (state.user.full_name || "U").trim().charAt(0).toUpperCase();

    const isAdmin = state.user.role === "Admin";
    document.getElementById("portal-role-label").textContent = isAdmin ? "Cổng Quản trị viên" : "Cổng Bệnh nhân";
    document.getElementById("user-nav").classList.toggle("hidden", isAdmin);
    document.getElementById("admin-nav").classList.toggle("hidden", !isAdmin);

    state.indicators = await apiFetch("/api/indicators");
    state.indicatorsByCode = Object.fromEntries(state.indicators.map((i) => [i.indicator_code, i]));

    if (isAdmin) {
      document.getElementById("topbar-patient-code").textContent = "ADMIN PORTAL";
      await loadAdminPortalData();
      activateTab("tab-admin-overview");
    } else {
      await loadUserPortalData();
      activateTab("tab-dashboard");
    }
  }

  // ---------------- User Portal ----------------
  async function loadUserPortalData() {
    const [profile, assessments] = await Promise.all([
      apiFetch("/api/profile"),
      apiFetch("/api/assessments"),
    ]);
    state.profile = profile;
    state.assessments = assessments;
    if (!state.selectedAssessmentId && assessments.length > 0) {
      state.selectedAssessmentId = assessments[0].assessment_id;
    }
    document.getElementById("topbar-patient-code").textContent = profile.patient_code || "BN-2026";
    renderDashboard();
    renderLabInputFields();
    renderProfileForm();
    renderHistoryTable();
  }

  function renderDashboard() {
    const cardsEl = document.getElementById("dashboard-risk-cards");
    const dominoEl = document.getElementById("dashboard-domino-box");
    const tbody = document.getElementById("dashboard-history-tbody");

    if (!state.assessments.length) {
      cardsEl.innerHTML = `<div class="card">Chưa có kỳ đánh giá nào. Hãy vào tab <strong>Đánh giá nguy cơ ML</strong> để thực hiện lần đo đầu tiên.</div>`;
      dominoEl.innerHTML = `<p class="muted">Chưa có dữ liệu trục Tim - Thận - Chuyển hóa.</p>`;
      tbody.innerHTML = `<tr><td colspan="7" class="muted">Chưa có lịch sử đo.</td></tr>`;
      return;
    }

    const latest = state.assessments[0];
    const predMap = Object.fromEntries(latest.predictions.map((p) => [p.disease_type, p]));

    cardsEl.innerHTML = ["Cardiovascular", "Diabetes", "CKD"]
      .map((disease) => {
        const p = predMap[disease];
        if (!p) return "";
        const tier = TIER_MAP[p.risk_level] || TIER_MAP.Medium;
        const delta =
          p.change_from_last_month === null || p.change_from_last_month === undefined
            ? "Kỳ đầu tiên"
            : `${p.change_from_last_month > 0 ? "+" : ""}${p.change_from_last_month.toFixed(1)}% so với kỳ trước`;
        const uncText =
          p.risk_max_uncertainty > p.risk_min_uncertainty
            ? `Khoảng bất định P10–P90: [${p.risk_min_uncertainty.toFixed(1)}% – ${p.risk_max_uncertainty.toFixed(1)}%]`
            : `Đầy đủ chỉ số (bất định ~0%)`;
        return `
          <div class="risk-card ${tier.cls}">
            <div class="risk-card-top">
              <strong>${esc(DISEASE_LABELS[disease])}</strong>
              <span class="badge ${tier.badge}">${esc(tier.label)}</span>
            </div>
            <div class="risk-value-row">
              <div class="risk-pct ${tier.cls}">${p.risk_percentage.toFixed(1)}%</div>
              <span class="muted">${esc(delta)}</span>
            </div>
            <div class="risk-meta-line">${esc(p.model_name || "Calibrated ML")}</div>
            <div class="risk-meta-line">${esc(uncText)}</div>
          </div>
        `;
      })
      .join("");

    // Render 6-month Trend Chart
    renderTrendChart();

    // Render Domino Insight
    const firstPredWithDomino = latest.predictions.find((p) => p.domino_insight && p.domino_insight.summary);
    const domino = (firstPredWithDomino && firstPredWithDomino.domino_insight) || {};
    const links = domino.links || [];
    dominoEl.innerHTML = `
      <p>${esc(domino.summary || "Đang phân tích liên kết trục Tim - Thận - Chuyển hóa.")}</p>
      ${links
        .map(
          (lk) => `
        <div class="domino-link">
          <strong>${esc(DISEASE_LABELS[lk.from] || lk.from)} → ${esc(DISEASE_LABELS[lk.to] || lk.to)}</strong>
          <span class="badge badge-info">${esc(lk.strength || "Moderate")}</span>
          <div class="muted">Yếu tố dẫn truyền: ${esc(lk.driver)}</div>
          ${lk.mechanism ? `<div>${esc(lk.mechanism)}</div>` : ""}
        </div>
      `
        )
        .join("")}
      <div class="medical-disclaimer-inline">${esc(latest.disclaimer)}</div>
    `;

    // Render Recent History Rows
    tbody.innerHTML = state.assessments
      .slice(0, 6)
      .map((a) => {
        const pm = Object.fromEntries(a.predictions.map((p) => [p.disease_type, p]));
        return `
          <tr>
            <td><strong>${esc(a.assessment_code)}</strong></td>
            <td>${esc(formatDateVN(a.assessment_date))}</td>
            <td>${a.calculated_bmi ? `${a.calculated_bmi} (${esc(a.bmi_wpro?.category || "")})` : "-"}</td>
            <td>${renderInlineRiskBadge(pm.Cardiovascular)}</td>
            <td>${renderInlineRiskBadge(pm.Diabetes)}</td>
            <td>${renderInlineRiskBadge(pm.CKD)}</td>
            <td>
              <button type="button" class="btn btn-outline btn-sm" onclick="window.__openAssessmentXai(${a.assessment_id})">
                Xem chi tiết &amp; XAI
              </button>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  function renderInlineRiskBadge(pred) {
    if (!pred) return "-";
    const tier = TIER_MAP[pred.risk_level] || TIER_MAP.Medium;
    return `<span class="badge ${tier.badge}">${pred.risk_percentage.toFixed(1)}%</span>`;
  }

  function renderTrendChart() {
    if (typeof Chart === "undefined") return;
    const canvas = document.getElementById("chart-risk-trend");
    if (!canvas) return;
    if (state.charts.trend) state.charts.trend.destroy();

    const chrono = [...state.assessments].reverse();
    const labels = chrono.map((a) => formatDateVN(a.assessment_date));
    const getSeries = (disease) =>
      chrono.map((a) => {
        const p = a.predictions.find((x) => x.disease_type === disease);
        return p ? p.risk_percentage : null;
      });

    state.charts.trend = new Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Tim mạch (%)",
            data: getSeries("Cardiovascular"),
            borderColor: "#0284C7",
            backgroundColor: "rgba(2, 132, 199, 0.1)",
            tension: 0.3,
            borderWidth: 2.5,
          },
          {
            label: "Tiểu đường Type 2 (%)",
            data: getSeries("Diabetes"),
            borderColor: "#D97706",
            backgroundColor: "rgba(217, 119, 6, 0.1)",
            tension: 0.3,
            borderWidth: 2.5,
          },
          {
            label: "Thận mạn CKD (%)",
            data: getSeries("CKD"),
            borderColor: "#16A34A",
            backgroundColor: "rgba(22, 163, 74, 0.1)",
            tension: 0.3,
            borderWidth: 2.5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { beginAtZero: true, max: 100, title: { display: true, text: "Xác suất sàng lọc (%)" } },
        },
      },
    });
  }

  // ---------------- Tab 2: 3-Step Assessment Stepper ----------------
  function setStepperStep(stepNum) {
    document.querySelectorAll(".step-pill").forEach((pill) => {
      pill.classList.toggle("active", Number(pill.dataset.step) === stepNum);
    });
    [1, 2, 3].forEach((n) => {
      document.getElementById(`assess-step-${n}`).classList.toggle("active", n === stepNum);
    });
  }

  function renderStep1Summary() {
    const p = state.profile;
    if (!p) return;
    const items = [
      ["Mã bệnh nhân", p.patient_code],
      ["Tuổi", `${p.age} tuổi`],
      ["Giới tính", p.gender === "Male" ? "Nam" : p.gender === "Female" ? "Nữ" : "Khác"],
      ["Chiều cao / Cân nặng", `${p.height_cm || "-"} cm / ${p.weight_kg || "-"} kg`],
      ["BMI (WPRO)", p.bmi ? `${p.bmi} (${p.bmi_wpro?.category || ""})` : "-"],
      ["Tiền sử Tim mạch GĐ", p.family_history_cardio ? "Có" : "Không"],
      ["Tiền sử Tiểu đường GĐ", p.family_history_diabetes ? "Có" : "Không"],
      ["Hút thuốc / Vận động", `${p.smoking_status} / ${p.physical_activity_level}`],
    ];
    document.getElementById("step1-profile-summary").innerHTML = items
      .map(([k, v]) => `<div class="summary-kv"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`)
      .join("");
  }

  const LAB_GROUPS = {
    "lab-group-vitals": ["HEIGHT", "WEIGHT", "SYS_BP", "DIA_BP", "PULSE"],
    "lab-group-metabolic": ["GLUCOSE", "HBA1C", "CHOLESTEROL", "TRIGLYCERIDE"],
    "lab-group-renal": ["CREATININ", "EGFR", "ALBUMIN_ACR", "BUN"],
  };

  function renderLabInputFields() {
    Object.entries(LAB_GROUPS).forEach(([containerId, codes]) => {
      const el = document.getElementById(containerId);
      el.innerHTML = codes
        .map((code) => {
          const ind = state.indicatorsByCode[code] || {};
          const defVal =
            code === "HEIGHT"
              ? state.profile?.height_cm || ""
              : code === "WEIGHT"
              ? state.profile?.weight_kg || ""
              : "";
          return `
            <div class="lab-field">
              <label for="lab-${code}">
                <span>${esc(ind.indicator_name || code)}</span>
                <span class="muted">${esc(ind.unit || "")}</span>
              </label>
              <input
                type="number"
                step="any"
                id="lab-${code}"
                data-code="${code}"
                value="${esc(defVal)}"
                placeholder="Bình thường: ${ind.normal_min ?? "-"}–${ind.normal_max ?? "-"}"
              />
              <div class="field-hint" id="hint-${code}"></div>
            </div>
          `;
        })
        .join("");
    });

    document.querySelectorAll("#tab-assess input[data-code]").forEach((inp) => {
      inp.addEventListener("input", validateStep2Realtime);
    });
    validateStep2Realtime();
  }

  function collectLabValues() {
    const metrics = {};
    document.querySelectorAll("#tab-assess input[data-code]").forEach((inp) => {
      const code = inp.dataset.code;
      const raw = inp.value.trim();
      metrics[code] = raw === "" ? null : Number(raw);
    });
    return metrics;
  }

  function validateStep2Realtime() {
    const metrics = collectLabValues();
    let hasError = false;
    const errors = [];

    Object.entries(metrics).forEach(([code, val]) => {
      const inp = document.getElementById(`lab-${code}`);
      const hint = document.getElementById(`hint-${code}`);
      const ind = state.indicatorsByCode[code];
      if (!inp || !hint || !ind) return;

      inp.classList.remove("input-error");
      if (val === null) {
        hint.className = "field-hint muted";
        hint.textContent = "Bỏ trống: sẽ mô phỏng bất định Q10–Q90";
        return;
      }
      if (!Number.isFinite(val) || val < ind.valid_min || val > ind.valid_max) {
        inp.classList.add("input-error");
        hint.className = "field-hint hint-error";
        hint.textContent = `Ngoài biên hợp lệ [${ind.valid_min} – ${ind.valid_max}]`;
        hasError = true;
        errors.push(`${ind.indicator_name} phải nằm trong [${ind.valid_min}, ${ind.valid_max}]`);
        return;
      }

      if (code === "EGFR") {
        if (val < ind.normal_min) {
          hint.className = "field-hint hint-warn";
          hint.textContent = `Thấp hơn ngưỡng tham chiếu (>= ${ind.normal_min})`;
        } else {
          hint.className = "field-hint hint-normal";
          hint.textContent = "Trong ngưỡng tham chiếu";
        }
      } else if (val < ind.normal_min || val > ind.normal_max) {
        hint.className = "field-hint hint-warn";
        hint.textContent = `Ngoài khoảng bình thường (${ind.normal_min}–${ind.normal_max})`;
      } else {
        hint.className = "field-hint hint-normal";
        hint.textContent = "Trong ngưỡng tham chiếu";
      }
    });

    if (metrics.SYS_BP !== null && metrics.DIA_BP !== null && metrics.SYS_BP <= metrics.DIA_BP) {
      document.getElementById("lab-SYS_BP").classList.add("input-error");
      document.getElementById("lab-DIA_BP").classList.add("input-error");
      document.getElementById("hint-SYS_BP").className = "field-hint hint-error";
      document.getElementById("hint-SYS_BP").textContent = "SYS_BP phải > DIA_BP";
      hasError = true;
      errors.push("Huyết áp tâm thu (SYS_BP) phải lớn hơn huyết áp tâm trương (DIA_BP).");
    }

    // Auto CKD-EPI 2021 eGFR preview
    const previewEl = document.getElementById("egfr-auto-preview");
    if (metrics.EGFR === null && metrics.CREATININ !== null && !hasError) {
      const egfrEst = computeEgfrCkdEpi2021(metrics.CREATININ, state.profile?.age || 45, state.profile?.gender || "Male");
      if (egfrEst !== null) {
        previewEl.classList.remove("hidden");
        previewEl.textContent = `Tự động ước tính eGFR (CKD-EPI 2021 không chủng tộc): ${egfrEst} mL/min/1.73m²`;
      }
    } else {
      previewEl.classList.add("hidden");
    }

    const banner = document.getElementById("step2-validation-banner");
    if (hasError) {
      banner.classList.remove("hidden");
      banner.textContent = errors.join(" · ");
    } else {
      banner.classList.add("hidden");
    }
    return !hasError;
  }

  function fillSampleLabs() {
    const sample = {
      HEIGHT: state.profile?.height_cm || 171,
      WEIGHT: state.profile?.weight_kg || 79,
      SYS_BP: 138,
      DIA_BP: 86,
      PULSE: 78,
      GLUCOSE: 6.4,
      HBA1C: 6.2,
      CHOLESTEROL: 5.8,
      TRIGLYCERIDE: 2.2,
      CREATININ: 98,
      EGFR: "",
      ALBUMIN_ACR: 34,
      BUN: 6.3,
    };
    Object.entries(sample).forEach(([k, v]) => {
      const inp = document.getElementById(`lab-${k}`);
      if (inp) inp.value = v;
    });
    validateStep2Realtime();
    showToast("Đã điền ca mẫu lâm sàng (bỏ trống eGFR để tự tính CKD-EPI 2021).", "info");
  }

  function clearSpecializedLabs() {
    ["GLUCOSE", "HBA1C", "CHOLESTEROL", "TRIGLYCERIDE", "CREATININ", "EGFR", "ALBUMIN_ACR", "BUN"].forEach((code) => {
      const inp = document.getElementById(`lab-${code}`);
      if (inp) inp.value = "";
    });
    validateStep2Realtime();
    showToast("Đã xóa các chỉ số xét nghiệm chuyên sâu để kiểm thử bất định Monte Carlo.", "warning");
  }

  function renderStep3Review() {
    const metrics = collectLabValues();
    const entries = Object.entries(metrics).map(([code, val]) => {
      const ind = state.indicatorsByCode[code];
      return [
        ind ? `${ind.indicator_name} (${ind.unit})` : code,
        val === null ? "Bỏ trống (Monte Carlo)" : String(val),
      ];
    });
    document.getElementById("step3-review-box").innerHTML = entries
      .map(([k, v]) => `<div class="summary-kv"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`)
      .join("");
  }

  async function runMlInference() {
    if (!validateStep2Realtime()) {
      showToast("Vui lòng sửa các lỗi biên sinh học ở Bước 2.", "error");
      setStepperStep(2);
      return;
    }
    const btn = document.getElementById("btn-run-ml-inference");
    btn.disabled = true;
    btn.textContent = "Đang chạy ML & TreeSHAP...";
    try {
      const metrics = collectLabValues();
      const notes = document.getElementById("assess-notes").value.trim() || null;
      const created = await apiFetch("/api/assessments", {
        method: "POST",
        body: JSON.stringify({ metrics, creatinine_unit: "µmol/L", notes }),
      });
      state.mlDetailsByAssessment[created.assessment_id] = created.ml_details || {};
      state.selectedAssessmentId = created.assessment_id;
      await loadUserPortalData();
      showToast("Phân tích ML & TreeSHAP hoàn tất!", "success");
      activateTab("tab-xai");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Chạy Mô hình Dự báo (ML Inference)";
    }
  }

  // ---------------- Tab 3: XAI & What-If Simulator ----------------
  window.__openAssessmentXai = (assessmentId) => {
    state.selectedAssessmentId = assessmentId;
    activateTab("tab-xai");
  };

  function getSelectedAssessment() {
    if (!state.assessments.length) return null;
    return (
      state.assessments.find((a) => a.assessment_id === Number(state.selectedAssessmentId)) ||
      state.assessments[0]
    );
  }

  function renderXaiView() {
    const selectEl = document.getElementById("xai-assessment-select");
    selectEl.innerHTML = state.assessments
      .map(
        (a) =>
          `<option value="${a.assessment_id}" ${
            a.assessment_id === Number(state.selectedAssessmentId) ? "selected" : ""
          }>${esc(a.assessment_code)} · ${esc(formatDateVN(a.assessment_date))}</option>`
      )
      .join("");

    const assessment = getSelectedAssessment();
    if (!assessment) {
      document.getElementById("xai-disease-cards").innerHTML = `<div class="card">Chưa có phiên đánh giá nào.</div>`;
      return;
    }

    const mlDetails = state.mlDetailsByAssessment[assessment.assessment_id] || {};
    const predMap = Object.fromEntries(assessment.predictions.map((p) => [p.disease_type, p]));

    document.getElementById("xai-disease-cards").innerHTML = ["Cardiovascular", "Diabetes", "CKD"]
      .map((disease) => {
        const p = predMap[disease];
        if (!p) return "";
        const det = mlDetails[disease] || {};
        const tier = TIER_MAP[p.risk_level] || TIER_MAP.Medium;
        const topMissing = det.top_missing_recommendation;
        const spread = det.uncertainty_spread ?? p.uncertainty_spread ?? 0;
        const uLevel = det.uncertainty_level || p.uncertainty_level || "Thấp";
        return `
          <div class="risk-card ${tier.cls}">
            <div class="risk-card-top">
              <strong>${esc(DISEASE_LABELS[disease])}</strong>
              <span class="badge ${tier.badge}">${esc(tier.label)}</span>
            </div>
            <div class="risk-value-row">
              <div class="risk-pct ${tier.cls}">${p.risk_percentage.toFixed(1)}%</div>
              <span class="badge badge-info">Bất định: ${esc(uLevel)} (${spread.toFixed(1)}%)</span>
            </div>
            <div class="risk-meta-line">Khoảng P10–P90: [${p.risk_min_uncertainty.toFixed(1)}% – ${p.risk_max_uncertainty.toFixed(1)}%]</div>
            ${
              topMissing
                ? `<div class="auto-preview-box">Top-1 nên bổ sung: ${esc(topMissing.name)} (biên độ ±${topMissing.swing_percentage}%)</div>`
                : `<div class="risk-meta-line">Đủ dữ liệu cốt lõi cho mô hình.</div>`
            }
          </div>
        `;
      })
      .join("");

    renderSelectedDiseaseShapAndNarration(assessment);
    renderWhatIfControls(assessment);
  }

  function renderSelectedDiseaseShapAndNarration(assessment) {
    const disease = state.selectedDisease;
    const pred = assessment.predictions.find((p) => p.disease_type === disease);
    const mlDet = (state.mlDetailsByAssessment[assessment.assessment_id] || {})[disease];
    const shapList = (mlDet && mlDet.shap_explanations) || (pred && pred.shap_explanations) || [];

    document.getElementById("shap-chart-title").textContent = `Giải thích TreeSHAP — ${DISEASE_LABELS[disease]}`;

    if (typeof Chart !== "undefined") {
      const canvas = document.getElementById("chart-shap-bars");
      if (state.charts.shap) state.charts.shap.destroy();
      const topShap = shapList.slice(0, 10);
      state.charts.shap = new Chart(canvas.getContext("2d"), {
        type: "bar",
        data: {
          labels: topShap.map((s) => `${s.indicator_name || s.feature_name || s.indicator_code} (${s.snapshot_value})`),
          datasets: [
            {
              label: "Đóng góp tương đối (%)",
              data: topShap.map((s) => s.shap_percentage),
              backgroundColor: topShap.map((s) => (s.shap_percentage >= 0 ? "#DC2626" : "#16A34A")),
              borderRadius: 6,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { title: { display: true, text: "Tác động (+/- %) lên điểm rủi ro mô hình" } },
          },
          plugins: { legend: { display: false } },
        },
      });
    }

    const narBox = document.getElementById("xai-narration-box");
    if (!pred) {
      narBox.innerHTML = `<p class="muted">Không có dữ liệu diễn giải cho bệnh lý này.</p>`;
      return;
    }
    const domino = pred.domino_insight || {};
    narBox.innerHTML = `
      <div>
        <strong>Nhận định mô hình:</strong>
        <p>${esc(pred.medical_narration)}</p>
      </div>
      <div>
        <strong>Khuyến nghị sàng lọc:</strong>
        <ul class="rec-list">${(pred.recommendations || []).map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      </div>
      <div>
        <strong>Hiệu ứng Domino Tim – Thận – Chuyển hóa:</strong>
        <p>${esc(domino.summary || "")}</p>
      </div>
      <div class="medical-disclaimer-inline">${esc(assessment.disclaimer)}</div>
    `;
  }

  function renderWhatIfControls(assessment) {
    const p = state.profile || {};
    document.getElementById("whatif-locked-badges").innerHTML = `
      <span class="badge badge-info">Khóa cố định · Tuổi: ${esc(p.age)}</span>
      <span class="badge badge-info">Giới tính: ${p.gender === "Male" ? "Nam" : "Nữ"}</span>
      <span class="badge badge-info">Tiền sử Tim mạch GĐ: ${p.family_history_cardio ? "Có" : "Không"}</span>
      <span class="badge badge-info">Tiền sử Tiểu đường GĐ: ${p.family_history_diabetes ? "Có" : "Không"}</span>
    `;

    const mMap = Object.fromEntries((assessment.metrics || []).map((m) => [m.indicator_code, m.metric_value]));
    const sliders = [
      { key: "WeightKg", label: "Cân nặng (kg)", min: 40, max: 140, step: 0.5, val: assessment.current_weight_kg || p.weight_kg || 75 },
      { key: "SYS_BP", label: "Huyết áp tâm thu (mmHg)", min: 90, max: 200, step: 1, val: mMap.SYS_BP || 130 },
      { key: "DIA_BP", label: "Huyết áp tâm trương (mmHg)", min: 55, max: 120, step: 1, val: mMap.DIA_BP || 82 },
      { key: "GLUCOSE", label: "Đường huyết đói (mmol/L)", min: 3.8, max: 16, step: 0.1, val: mMap.GLUCOSE || 5.8 },
      { key: "HBA1C", label: "HbA1c (%)", min: 4.2, max: 12, step: 0.1, val: mMap.HBA1C || 5.9 },
      { key: "CHOLESTEROL", label: "Cholesterol (mmol/L)", min: 2.8, max: 10, step: 0.1, val: mMap.CHOLESTEROL || 5.3 },
      { key: "TRIGLYCERIDE", label: "Triglyceride (mmol/L)", min: 0.4, max: 8, step: 0.1, val: mMap.TRIGLYCERIDE || 1.8 },
    ];

    const container = document.getElementById("whatif-sliders-container");
    container.innerHTML =
      sliders
        .map(
          (s) => `
      <div class="slider-item">
        <div class="slider-label-row">
          <label for="wi-${s.key}">${esc(s.label)}</label>
          <strong id="wi-val-${s.key}">${s.val}</strong>
        </div>
        <input type="range" id="wi-${s.key}" data-wi-key="${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" value="${s.val}" />
      </div>
    `
        )
        .join("") +
      `
      <div class="slider-item">
        <div class="slider-label-row"><label for="wi-SmokingStatus">Hút thuốc</label></div>
        <select id="wi-SmokingStatus">
          <option value="Never" ${p.smoking_status === "Never" ? "selected" : ""}>Không hút (Never)</option>
          <option value="Former" ${p.smoking_status === "Former" ? "selected" : ""}>Đã bỏ (Former)</option>
          <option value="Current" ${p.smoking_status === "Current" ? "selected" : ""}>Đang hút (Current)</option>
        </select>
      </div>
      <div class="slider-item">
        <div class="slider-label-row"><label for="wi-PhysicalActivityLevel">Vận động thể lực</label></div>
        <select id="wi-PhysicalActivityLevel">
          <option value="Sedentary" ${p.physical_activity_level === "Sedentary" ? "selected" : ""}>Ít vận động</option>
          <option value="Moderate" ${p.physical_activity_level === "Moderate" ? "selected" : ""}>Trung bình</option>
          <option value="Active" ${p.physical_activity_level === "Active" ? "selected" : ""}>Tích cực</option>
        </select>
      </div>
    `;

    container.querySelectorAll("input[data-wi-key]").forEach((slider) => {
      slider.addEventListener("input", () => {
        const key = slider.dataset.wiKey;
        if (key === "SYS_BP" || key === "DIA_BP") {
          const sysEl = document.getElementById("wi-SYS_BP");
          const diaEl = document.getElementById("wi-DIA_BP");
          if (Number(sysEl.value) < Number(diaEl.value) + 15) {
            if (key === "SYS_BP") diaEl.value = Math.max(55, Number(sysEl.value) - 15);
            else sysEl.value = Math.min(200, Number(diaEl.value) + 15);
            document.getElementById("wi-val-SYS_BP").textContent = sysEl.value;
            document.getElementById("wi-val-DIA_BP").textContent = diaEl.value;
          }
        }
        document.getElementById(`wi-val-${key}`).textContent = slider.value;
      });
    });

    executeWhatIf(false);
  }

  async function executeWhatIf(useCustomOverrides) {
    const assessment = getSelectedAssessment();
    if (!assessment) return;

    let overrides = null;
    if (useCustomOverrides) {
      overrides = {};
      document.querySelectorAll("#whatif-sliders-container input[data-wi-key]").forEach((sl) => {
        overrides[sl.dataset.wiKey] = Number(sl.value);
      });
      overrides.SmokingStatus = document.getElementById("wi-SmokingStatus").value;
      overrides.PhysicalActivityLevel = document.getElementById("wi-PhysicalActivityLevel").value;
    }

    try {
      const res = await apiFetch("/api/ml/what-if", {
        method: "POST",
        body: JSON.stringify({
          disease_type: state.selectedDisease,
          assessment_id: assessment.assessment_id,
          overrides,
        }),
      });

      if (typeof Chart !== "undefined") {
        const canvas = document.getElementById("chart-whatif-compare");
        if (state.charts.whatIf) state.charts.whatIf.destroy();
        state.charts.whatIf = new Chart(canvas.getContext("2d"), {
          type: "bar",
          data: {
            labels: ["Trước mô phỏng", "Sau mô phỏng", `Ngưỡng an toàn (${res.target_threshold_low}%)`],
            datasets: [
              {
                label: "Xác suất (%)",
                data: [res.baseline_risk_percentage, res.simulated_risk_percentage, res.target_threshold_low],
                backgroundColor: ["#64748B", res.simulated_risk_percentage < res.baseline_risk_percentage ? "#16A34A" : "#D97706", "#0284C7"],
                borderRadius: 8,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true, max: 100 } },
            plugins: { legend: { display: false } },
          },
        });
      }

      const changesHtml = res.recommended_changes.length
        ? `<ul class="rec-list">${res.recommended_changes
            .map((c) => `<li><strong>${esc(c.label)}:</strong> ${esc(c.from)} → <strong>${esc(c.to)}</strong></li>`)
            .join("")}</ul>`
        : `<p class="muted">Các chỉ số đã nằm gần mức tối ưu hoặc không có thay đổi đáng kể.</p>`;

      document.getElementById("whatif-result-summary").innerHTML = `
        <div><strong>Chế độ:</strong> ${res.mode === "auto_optimize" ? "Tự động tối ưu nỗ lực L1" : "Tùy chỉnh thanh trượt"} ·
          <strong>Thay đổi nguy cơ:</strong> ${res.baseline_risk_percentage}% → <strong>${res.simulated_risk_percentage}%</strong> (${res.risk_delta > 0 ? "+" : ""}${res.risk_delta}%)</div>
        <div class="muted">Đạt ngưỡng an toàn (&lt; ${res.target_threshold_low}%): <strong>${res.target_achieved ? "Có" : "Chưa"}</strong> · Điểm nỗ lực L1: ${res.l1_effort_score}</div>
        ${changesHtml}
        <div class="muted" style="margin-top:6px;">${esc(res.disclaimer)}</div>
      `;
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ---------------- Tab 4: Profile ----------------
  function renderProfileForm() {
    const p = state.profile;
    if (!p) return;
    document.getElementById("prof-dob").value = (p.date_of_birth || "").slice(0, 10);
    document.getElementById("prof-gender").value = p.gender || "Male";
    document.getElementById("prof-blood").value = p.blood_type || "O+";
    document.getElementById("prof-height").value = p.height_cm || 170;
    document.getElementById("prof-weight").value = p.weight_kg || 68;
    document.getElementById("prof-sleep").value = p.sleep_hours_per_day || 7;
    document.getElementById("prof-smoking").value = p.smoking_status || "Never";
    document.getElementById("prof-alcohol").value = p.alcohol_consumption || "None";
    document.getElementById("prof-activity").value = p.physical_activity_level || "Moderate";
    document.getElementById("prof-fam-cardio").checked = !!p.family_history_cardio;
    document.getElementById("prof-fam-diabetes").checked = !!p.family_history_diabetes;
    document.getElementById("prof-history").value = p.personal_medical_history || "";
    document.getElementById("prof-allergies").value = p.allergies || "";
    updateLiveProfileBmi();
  }

  function updateLiveProfileBmi() {
    const h = Number(document.getElementById("prof-height").value);
    const w = Number(document.getElementById("prof-weight").value);
    const badge = document.getElementById("profile-bmi-live-badge");
    if (h > 0 && w > 0) {
      const bmi = Math.round((w / Math.pow(h / 100, 2)) * 100) / 100;
      const cat = classifyBmiWproClient(bmi);
      badge.textContent = `BMI WPRO: ${bmi} (${cat})`;
    } else {
      badge.textContent = "BMI: --";
    }
  }

  // ---------------- Tab 5: History & PDF Export ----------------
  function renderHistoryTable() {
    const tbody = document.getElementById("full-history-tbody");
    if (!state.assessments.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted">Chưa có kỳ đánh giá nào.</td></tr>`;
      return;
    }
    tbody.innerHTML = state.assessments
      .map((a) => {
        const pm = Object.fromEntries(a.predictions.map((p) => [p.disease_type, p]));
        return `
          <tr>
            <td><strong>${esc(a.assessment_code)}</strong></td>
            <td>${esc(formatDateVN(a.assessment_date))}</td>
            <td>${a.current_height_cm || "-"} cm / ${a.current_weight_kg || "-"} kg</td>
            <td>${a.calculated_bmi ? `${a.calculated_bmi} (${esc(a.bmi_wpro?.category || "")})` : "-"}</td>
            <td>${renderInlineRiskBadge(pm.Cardiovascular)}</td>
            <td>${renderInlineRiskBadge(pm.Diabetes)}</td>
            <td>${renderInlineRiskBadge(pm.CKD)}</td>
            <td>
              <button type="button" class="btn btn-outline btn-sm" onclick="window.__openAssessmentXai(${a.assessment_id})">XAI</button>
              <button type="button" class="btn btn-primary btn-sm" onclick="window.__exportPdf(${a.assessment_id})">Xuất PDF</button>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  window.__exportPdf = async (assessmentId) => {
    const assessment = state.assessments.find((a) => a.assessment_id === Number(assessmentId));
    if (!assessment) return;
    const p = state.profile || {};
    const host = document.getElementById("pdf-export-wrapper");

    const metricsRows = (assessment.metrics || [])
      .map(
        (m) => `
      <tr>
        <td>${esc(m.indicator_name || m.indicator_code)}</td>
        <td><strong>${m.metric_value}</strong> ${esc(m.unit || "")}</td>
        <td>${esc(m.evaluation_status)}</td>
      </tr>`
      )
      .join("");

    const predsHtml = (assessment.predictions || [])
      .map((pr) => {
        const tier = TIER_MAP[pr.risk_level] || TIER_MAP.Medium;
        const topShap = (pr.shap_explanations || [])
          .slice(0, 4)
          .map((s) => `${s.indicator_name || s.indicator_code}: ${s.shap_percentage > 0 ? "+" : ""}${s.shap_percentage}%`)
          .join("; ");
        return `
          <tr>
            <td><strong>${esc(DISEASE_LABELS[pr.disease_type] || pr.disease_type)}</strong></td>
            <td><strong>${pr.risk_percentage.toFixed(1)}%</strong> [${pr.risk_min_uncertainty.toFixed(1)}% – ${pr.risk_max_uncertainty.toFixed(1)}%]</td>
            <td>${esc(tier.label)}</td>
            <td>${esc(topShap)}</td>
          </tr>
        `;
      })
      .join("");

    const recsHtml = (assessment.predictions || [])
      .map(
        (pr) =>
          `<p><strong>${esc(DISEASE_LABELS[pr.disease_type])}:</strong> ${esc(pr.medical_narration)}</p>`
      )
      .join("");

    host.innerHTML = `
      <div class="pdf-report">
        <h2>PHIẾU KẾT QUẢ SÀNG LỌC NGUY CƠ SỨC KHỎE HEALTHAI</h2>
        <p>Mã kỳ đo: <strong>${esc(assessment.assessment_code)}</strong> · Ngày đánh giá: <strong>${esc(formatDateVN(assessment.assessment_date))}</strong></p>
        <hr />
        <p><strong>Họ tên:</strong> ${esc(state.user?.full_name)} · <strong>Mã BN:</strong> ${esc(p.patient_code)} · <strong>Tuổi / Giới tính:</strong> ${esc(p.age)} / ${p.gender === "Male" ? "Nam" : "Nữ"} · <strong>BMI (WPRO):</strong> ${assessment.calculated_bmi || "-"} (${esc(assessment.bmi_wpro?.category || "-")})</p>
        <h3>1. Bảng chỉ số đo lâm sàng &amp; xét nghiệm</h3>
        <table><thead><tr><th>Chỉ số</th><th>Giá trị</th><th>Đánh giá</th></tr></thead><tbody>${metricsRows}</tbody></table>
        <h3>2. Kết quả phân tích ML &amp; Giải thích TreeSHAP</h3>
        <table><thead><tr><th>Nhóm bệnh</th><th>Xác suất [P10–P90]</th><th>Phân tầng</th><th>Đóng góp SHAP nổi bật</th></tr></thead><tbody>${predsHtml}</tbody></table>
        <h3>3. Diễn giải &amp; Khuyến nghị</h3>
        ${recsHtml}
        <div style="margin-top:14px;padding:10px;border:1px solid #0284C7;background:#F0F9FF;">
          <strong>TUYÊN BỐ MIỄN TRỪ TRÁCH NHIỆM Y KHOA:</strong> ${esc(assessment.disclaimer)} Phiếu này được tạo tự động phục vụ theo dõi cá nhân, không có giá trị pháp lý thay thế văn bản chẩn đoán y khoa và không thay cho bác sĩ điều trị.
        </div>
      </div>
    `;

    if (typeof html2pdf !== "undefined") {
      try {
        await html2pdf()
          .set({
            margin: 10,
            filename: `HealthAI_Report_${assessment.assessment_code}.pdf`,
            image: { type: "jpeg", quality: 0.96 },
            html2canvas: { scale: 2 },
            jsPDF: { unit: "mm", format: "a4", orientation: "portrait" },
          })
          .from(host.firstElementChild)
          .save();
        showToast("Đã xuất báo cáo PDF thành công.", "success");
        return;
      } catch {
        // fallback below
      }
    }
    const win = window.open("", "_blank");
    if (win) {
      win.document.write(`<html><head><title>Báo cáo HealthAI</title></head><body>${host.innerHTML}</body></html>`);
      win.document.close();
      win.print();
    } else {
      showToast("Trình duyệt đang chặn popup in PDF.", "warning");
    }
  };

  // ---------------- Admin Portal ----------------
  async function loadAdminPortalData() {
    const [overview, modelsData, users] = await Promise.all([
      apiFetch("/api/admin/overview"),
      apiFetch("/api/admin/models"),
      apiFetch("/api/admin/users"),
    ]);
    state.adminOverview = overview;
    state.adminModels = modelsData.models || [];
    state.adminUsers = users;

    renderAdminOverview();
    renderAdminTriageControls();
    renderAdminUsersTable();
  }

  function renderAdminOverview() {
    const ov = state.adminOverview || {};
    document.getElementById("admin-kpi-cards").innerHTML = `
      <div class="kpi-card"><span>Tổng người dùng</span><strong>${ov.total_users ?? 0}</strong></div>
      <div class="kpi-card"><span>Tổng lượt đánh giá</span><strong>${ov.total_assessments ?? 0}</strong></div>
      <div class="kpi-card"><span>Mô hình đang hoạt động</span><strong>${ov.active_models_count ?? 0}/3</strong></div>
      <div class="kpi-card"><span>F2 / F1 Trung bình (Test)</span><strong>${((ov.avg_f2 || 0) * 100).toFixed(1)}% / ${((ov.avg_f1 || 0) * 100).toFixed(1)}%</strong></div>
    `;

    document.getElementById("admin-models-tbody").innerHTML = state.adminModels
      .map(
        (m) => `
      <tr>
        <td><strong>${esc(m.model_name)}</strong></td>
        <td>${esc(DISEASE_LABELS[m.disease_type] || m.disease_type)}</td>
        <td>${(m.accuracy * 100).toFixed(1)}%</td>
        <td>${(m.precision_score * 100).toFixed(1)}%</td>
        <td>${(m.recall_score * 100).toFixed(1)}%</td>
        <td>${(m.f1_score * 100).toFixed(1)}%</td>
        <td><strong>${(m.f2_score * 100).toFixed(1)}%</strong></td>
        <td>${m.pr_auc?.toFixed(4) ?? "-"}</td>
        <td>${m.brier_score?.toFixed(4) ?? "-"}</td>
        <td><span class="badge badge-info">${m.threshold_low} / ${m.threshold_high}</span></td>
      </tr>
    `
      )
      .join("");

    document.getElementById("admin-fairness-container").innerHTML = state.adminModels
      .map((m) => {
        const fa = m.fairness_audit || {};
        const byGender = fa.by_gender || {};
        const byAge = fa.by_age_group || {};
        const rows = [
          ...Object.entries(byGender).map(([g, v]) => [`Giới tính: ${g}`, v]),
          ...Object.entries(byAge).map(([a, v]) => [`Nhóm tuổi: ${a}`, v]),
        ];
        return `
          <div class="fairness-card">
            <h4>${esc(DISEASE_LABELS[m.disease_type] || m.disease_type)}</h4>
            <table class="data-table">
              <thead><tr><th>Nhóm</th><th>Số mẫu</th><th>Recall</th><th>Precision</th></tr></thead>
              <tbody>
                ${rows
                  .map(
                    ([label, v]) => `
                  <tr>
                    <td>${esc(label)}</td>
                    <td>${v.count}</td>
                    <td><strong>${v.recall !== null ? `${(v.recall * 100).toFixed(1)}%` : "-"}</strong></td>
                    <td>${v.precision !== null ? `${(v.precision * 100).toFixed(1)}%` : "-"}</td>
                  </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        `;
      })
      .join("");
  }

  function renderAdminTriageControls() {
    const sel = document.getElementById("admin-triage-model-select");
    sel.innerHTML = state.adminModels
      .map((m) => `<option value="${m.model_id}">${esc(m.model_name)} (${esc(DISEASE_LABELS[m.disease_type])})</option>`)
      .join("");
    syncTriageSlidersToSelected();
  }

  function syncTriageSlidersToSelected() {
    const id = Number(document.getElementById("admin-triage-model-select").value);
    const m = state.adminModels.find((x) => x.model_id === id);
    if (!m) return;
    document.getElementById("triage-low-slider").value = m.threshold_low;
    document.getElementById("triage-high-slider").value = m.threshold_high;
    document.getElementById("triage-low-val").textContent = m.threshold_low;
    document.getElementById("triage-high-val").textContent = m.threshold_high;
    loadThresholdHistory(id);
  }

  async function loadThresholdHistory(modelId) {
    try {
      const hist = await apiFetch(`/api/admin/models/${modelId}/threshold-history`);
      const box = document.getElementById("triage-history-box");
      if (!hist.length) {
        box.innerHTML = "Chưa có lịch sử điều chỉnh ngưỡng thủ công cho mô hình này.";
        return;
      }
      const latest = hist[hist.length - 1];
      box.innerHTML = `Lần hiệu chỉnh gần nhất: ${esc(formatDateVN(latest.timestamp))} bởi ${esc(latest.admin_email)} (${latest.new_threshold_low} / ${latest.new_threshold_high})`;
    } catch {
      // ignore
    }
  }

  async function saveAdminThresholds() {
    const modelId = Number(document.getElementById("admin-triage-model-select").value);
    const tLow = Number(document.getElementById("triage-low-slider").value);
    const tHigh = Number(document.getElementById("triage-high-slider").value);
    try {
      const res = await apiFetch(`/api/admin/models/${modelId}/thresholds`, {
        method: "PUT",
        body: JSON.stringify({ threshold_low: tLow, threshold_high: tHigh }),
      });
      const cm = res.confusion_matrix;
      const vm = res.validation_metrics;
      document.getElementById("triage-cm-box").innerHTML = `
        <div class="cm-cell"><span>True Positive (TP)</span><strong style="color:var(--safe)">${cm.tp}</strong></div>
        <div class="cm-cell"><span>False Positive (FP)</span><strong style="color:var(--warn)">${cm.fp}</strong></div>
        <div class="cm-cell"><span>False Negative (FN)</span><strong style="color:var(--danger)">${cm.fn}</strong></div>
        <div class="cm-cell"><span>True Negative (TN)</span><strong>${cm.tn}</strong></div>
      `;

      if (typeof Chart !== "undefined") {
        const canvas = document.getElementById("chart-admin-tradeoff");
        if (state.charts.adminTradeoff) state.charts.adminTradeoff.destroy();
        state.charts.adminTradeoff = new Chart(canvas.getContext("2d"), {
          type: "bar",
          data: {
            labels: ["Recall (Val)", "Precision (Val)", "F1-Score (Val)", "F2-Score (Val)"],
            datasets: [
              {
                label: "Chỉ số tập Validation (%)",
                data: [vm.recall * 100, vm.precision * 100, vm.f1 * 100, vm.f2 * 100],
                backgroundColor: ["#0284C7", "#D97706", "#64748B", "#16A34A"],
                borderRadius: 6,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true, max: 100 } },
            plugins: { legend: { display: false } },
          },
        });
      }

      await loadAdminPortalData();
      document.getElementById("admin-triage-model-select").value = String(modelId);
      loadThresholdHistory(modelId);
      showToast("Đã lưu ngưỡng kép & tính lại Confusion Matrix trên tập Validation!", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderAdminUsersTable() {
    document.getElementById("admin-users-tbody").innerHTML = state.adminUsers
      .map((u) => {
        const isActive = u.status === "Active" || u.status === "Hoạt động";
        const nextStatus = isActive ? "Khóa" : "Hoạt động";
        const nextRole = u.role === "Admin" ? "User" : "Admin";
        return `
          <tr>
            <td>#${u.user_id}</td>
            <td><strong>${esc(u.full_name)}</strong></td>
            <td>${esc(u.email)}</td>
            <td><span class="badge badge-info">${esc(u.role)}</span></td>
            <td><span class="badge ${isActive ? "badge-safe" : "badge-danger"}">${esc(u.status)}</span></td>
            <td>${esc(formatDateVN(u.created_at))}</td>
            <td>
              <button type="button" class="btn btn-outline btn-sm" onclick="window.__adminUpdateUser(${u.user_id}, {status: '${nextStatus}'})">
                ${isActive ? "Khóa TK" : "Mở khóa"}
              </button>
              <button type="button" class="btn btn-outline btn-sm" onclick="window.__adminUpdateUser(${u.user_id}, {role: '${nextRole}'})">
                Đổi thành ${nextRole}
              </button>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  window.__adminUpdateUser = async (userId, payload) => {
    try {
      await apiFetch(`/api/admin/users/${userId}`, {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      await loadAdminPortalData();
      showToast("Đã cập nhật tài khoản người dùng.", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  };

  // ---------------- Event Wiring ----------------
  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".auth-tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchAuthTab(btn.dataset.authTab));
    });

    document.getElementById("btn-fill-demo-user").addEventListener("click", () => {
      document.getElementById("login-email").value = "dat.nguyen@healthai.vn";
      document.getElementById("login-password").value = "123456";
    });
    document.getElementById("btn-fill-demo-admin").addEventListener("click", () => {
      document.getElementById("login-email").value = "admin@healthai.vn";
      document.getElementById("login-password").value = "admin123";
    });

    document.getElementById("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await apiFetch("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({
            email: document.getElementById("login-email").value.trim(),
            password: document.getElementById("login-password").value,
          }),
        });
        state.token = res.access_token;
        state.user = res.user;
        localStorage.setItem(TOKEN_KEY, state.token);
        showToast(`Chào mừng ${res.user.full_name}!`, "success");
        await enterPortal();
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    document.getElementById("register-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await apiFetch("/api/auth/register", {
          method: "POST",
          body: JSON.stringify({
            full_name: document.getElementById("reg-fullname").value.trim(),
            email: document.getElementById("reg-email").value.trim(),
            password: document.getElementById("reg-password").value,
            date_of_birth: document.getElementById("reg-dob").value,
            gender: document.getElementById("reg-gender").value,
            height_cm: Number(document.getElementById("reg-height").value),
            weight_kg: Number(document.getElementById("reg-weight").value),
          }),
        });
        state.token = res.access_token;
        state.user = res.user;
        localStorage.setItem(TOKEN_KEY, state.token);
        showToast("Đăng ký tài khoản thành công!", "success");
        await enterPortal();
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });
    document.getElementById("btn-logout").addEventListener("click", () => logout(true));
    document.getElementById("btn-toggle-sidebar").addEventListener("click", () => {
      document.getElementById("sidebar").classList.toggle("open");
    });

    document.getElementById("btn-goto-new-assess").addEventListener("click", () => activateTab("tab-assess"));
    document.getElementById("btn-step1-edit-profile").addEventListener("click", () => activateTab("tab-profile"));
    document.getElementById("btn-step1-next").addEventListener("click", () => setStepperStep(2));
    document.getElementById("btn-step2-prev").addEventListener("click", () => setStepperStep(1));
    document.getElementById("btn-step2-next").addEventListener("click", () => {
      if (!validateStep2Realtime()) {
        showToast("Dữ liệu chưa hợp lệ. Vui lòng kiểm tra cảnh báo đỏ.", "error");
        return;
      }
      renderStep3Review();
      setStepperStep(3);
    });
    document.getElementById("btn-step3-prev").addEventListener("click", () => setStepperStep(2));
    document.getElementById("btn-fill-sample-labs").addEventListener("click", fillSampleLabs);
    document.getElementById("btn-clear-specialized-labs").addEventListener("click", clearSpecializedLabs);
    document.getElementById("btn-run-ml-inference").addEventListener("click", runMlInference);

    document.getElementById("xai-assessment-select").addEventListener("change", (e) => {
      state.selectedAssessmentId = Number(e.target.value);
      renderXaiView();
    });
    document.querySelectorAll("#xai-disease-tabs .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#xai-disease-tabs .pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.selectedDisease = btn.dataset.disease;
        const a = getSelectedAssessment();
        if (a) {
          renderSelectedDiseaseShapAndNarration(a);
          renderWhatIfControls(a);
        }
      });
    });

    document.getElementById("btn-whatif-auto").addEventListener("click", () => executeWhatIf(false));
    document.getElementById("btn-whatif-custom").addEventListener("click", () => executeWhatIf(true));

    document.getElementById("prof-height").addEventListener("input", updateLiveProfileBmi);
    document.getElementById("prof-weight").addEventListener("input", updateLiveProfileBmi);
    document.getElementById("profile-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const updated = await apiFetch("/api/profile", {
          method: "PUT",
          body: JSON.stringify({
            date_of_birth: document.getElementById("prof-dob").value,
            gender: document.getElementById("prof-gender").value,
            blood_type: document.getElementById("prof-blood").value,
            height_cm: Number(document.getElementById("prof-height").value),
            weight_kg: Number(document.getElementById("prof-weight").value),
            sleep_hours_per_day: Number(document.getElementById("prof-sleep").value),
            smoking_status: document.getElementById("prof-smoking").value,
            alcohol_consumption: document.getElementById("prof-alcohol").value,
            physical_activity_level: document.getElementById("prof-activity").value,
            family_history_cardio: document.getElementById("prof-fam-cardio").checked,
            family_history_diabetes: document.getElementById("prof-fam-diabetes").checked,
            personal_medical_history: document.getElementById("prof-history").value,
            allergies: document.getElementById("prof-allergies").value,
          }),
        });
        state.profile = updated;
        renderProfileForm();
        renderLabInputFields();
        showToast("Đã cập nhật Hồ sơ sức khỏe!", "success");
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    document.getElementById("admin-triage-model-select").addEventListener("change", syncTriageSlidersToSelected);
    document.getElementById("triage-low-slider").addEventListener("input", (e) => {
      document.getElementById("triage-low-val").textContent = e.target.value;
    });
    document.getElementById("triage-high-slider").addEventListener("input", (e) => {
      document.getElementById("triage-high-val").textContent = e.target.value;
    });
    document.getElementById("btn-save-thresholds").addEventListener("click", saveAdminThresholds);

    bootstrapSession();
  });
})();
