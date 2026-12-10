/* HealthAI SPA Frontend Logic — Hospital Clean UI (100% Vietnamese Localization) */
(() => {
  "use strict";

  const TOKEN_KEY = "healthai_token";

  const DISEASE_LABELS = {
    Cardiovascular: "Bệnh lý Tim mạch",
    Diabetes: "Tiểu đường Type 2",
    CKD: "Bệnh thận mạn",
  };

  const TIER_MAP = {
    Low: { label: "Thấp (An toàn)", short: "An toàn", badge: "badge-safe", cls: "tier-low", color: "#16A34A", bg: "#DCFCE7" },
    Medium: { label: "Trung bình (Vùng xám)", short: "Vùng xám", badge: "badge-warn", cls: "tier-medium", color: "#D97706", bg: "#FEF3C7" },
    High: { label: "Cao (Cần khám sớm)", short: "Nguy cơ cao", badge: "badge-danger", cls: "tier-high", color: "#DC2626", bg: "#FEE2E2" },
  };

  const FEATURE_VN_MAP = {
    AGE: "Độ tuổi",
    GENDER_MALE: "Giới tính",
    HEIGHT: "Chiều cao (cm)",
    WEIGHT: "Cân nặng (kg)",
    WeightKg: "Cân nặng (kg)",
    BMI: "Chỉ số khối cơ thể (BMI)",
    SYS_BP: "Huyết áp tâm thu (mmHg)",
    DIA_BP: "Huyết áp tâm trương (mmHg)",
    PULSE: "Nhịp tim lúc nghỉ (nhịp/phút)",
    GLUCOSE: "Đường huyết lúc đói (mmol/L)",
    FASTING_GLUCOSE: "Đường huyết lúc đói (mmol/L)",
    HBA1C: "Chỉ số đường huyết HbA1c (%)",
    CHOLESTEROL: "Cholesterol toàn phần (mmol/L)",
    TOTAL_CHOLESTEROL: "Cholesterol toàn phần (mmol/L)",
    TRIGLYCERIDE: "Mỡ máu Triglyceride (mmol/L)",
    CREATININ: "Creatinine huyết thanh (µmol/L)",
    CREATININE: "Creatinine huyết thanh (µmol/L)",
    ALBUMIN_ACR: "Tỷ lệ đạm niệu (ACR, mg/g)",
    ACR: "Tỷ lệ đạm niệu (ACR, mg/g)",
    BUN: "Ure máu (BUN, mmol/L)",
    EGFR: "Độ lọc cầu thận (eGFR)",
    SMOKING_CODE: "Tình trạng hút thuốc",
    SMOKING_STATUS: "Tình trạng hút thuốc",
    ALCOHOL_CODE: "Mức tiêu thụ rượu bia",
    ACTIVITY_CODE: "Mức độ vận động",
    PHYSICAL_ACTIVITY: "Mức độ vận động",
    SLEEP_HOURS: "Thời lượng ngủ mỗi ngày (giờ)",
    FAMILY_HISTORY_CARDIO: "Tiền sử gia đình mắc bệnh tim",
    FAMILY_HISTORY_DIABETES: "Tiền sử gia đình tiểu đường",
  };

  const ENUM_VN_MAP = {
    Never: "Không hút",
    Former: "Đã bỏ thuốc",
    Current: "Đang hút thuốc",
    None: "Không uống",
    Sedentary: "Ít vận động",
    Low: "Thấp",
    Moderate: "Trung bình",
    Active: "Vận động tích cực",
    High: "Cao",
    Heavy: "Uống nhiều",
    Male: "Nam",
    Female: "Nữ",
    Other: "Khác",
    Normal: "Bình thường",
    Warning: "Cần chú ý",
    Critical: "Bất thường cao",
    Active_Status: "Hoạt động",
  };

  const STRENGTH_VN = {
    High: { label: "Tác động mạnh", badge: "badge-danger", stroke: "#DC2626" },
    Moderate: { label: "Tác động trung bình", badge: "badge-warn", stroke: "#D97706" },
    Low: { label: "Liên kết ổn định", badge: "badge-safe", stroke: "#16A34A" },
  };

  const TAB_TITLES = {
    "tab-dashboard": ["Tổng quan sức khỏe", "Theo dõi toàn diện nguy cơ Tim mạch · Tiểu đường Type 2 · Bệnh thận mạn"],
    "tab-assess": ["Phân tích Nguy cơ Sức khỏe", "Quy trình 3 bước nhập chỉ số và đánh giá nguy cơ đa bệnh lý"],
    "tab-xai": ["Giải thích AI & Mô phỏng Cải thiện Lối sống", "Hiểu rõ nguyên nhân nguy cơ và thử nghiệm thay đổi lối sống an toàn"],
    "tab-profile": ["Hồ sơ sức khỏe", "Quản lý thông tin cá nhân, chỉ số BMI chuẩn Châu Á và thói quen sinh hoạt"],
    "tab-history": ["Lịch sử & Xuất Báo cáo PDF", "Tra cứu các kỳ kiểm tra và tải phiếu báo cáo y tế tiếng Việt"],
    "tab-admin-overview": ["Giám sát Hệ thống & Kiểm toán Công bằng", "Hiệu năng thực nghiệm trên tập Kiểm thử và Độ nhạy theo từng nhóm"],
    "tab-admin-triage": ["Điều chỉnh Ngưỡng phân tầng kép", "Hiệu chỉnh ngưỡng trên tập Thẩm định (Validation) và xem Ma trận nhầm lẫn"],
    "tab-admin-users": ["Quản lý Tài khoản Người dùng", "Theo dõi trạng thái, khóa/mở khóa và phân quyền hệ thống"],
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

  function vnFeatureName(codeOrName) {
    if (!codeOrName) return "";
    return FEATURE_VN_MAP[codeOrName] || codeOrName;
  }

  function vnEnum(val) {
    if (val === null || val === undefined) return "-";
    if (val === "Active") return "Hoạt động";
    return ENUM_VN_MAP[val] || String(val);
  }

  function vnActivity(val) {
    if (val === "Sedentary" || val === "Low") return "Ít vận động";
    if (val === "Moderate") return "Vận động trung bình";
    if (val === "Active" || val === "High") return "Vận động tích cực";
    return val || "-";
  }

  function vnSmoking(val) {
    if (val === "Never") return "Không hút";
    if (val === "Former") return "Đã bỏ thuốc";
    if (val === "Current") return "Đang hút thuốc";
    return val || "-";
  }

  function localizeText(text) {
    if (!text) return "";
    return String(text)
      .replace(/Cardio-Renal-Metabolic \(CRM\)/g, "Liên kết Tim mạch – Thận – Chuyển hóa")
      .replace(/\bCardiovascular\b/g, "Bệnh lý Tim mạch")
      .replace(/\bDiabetes\b/g, "Tiểu đường Type 2")
      .replace(/\bCKD\b/g, "Bệnh thận mạn")
      .replace(/\bSYS_BP\b/g, "Huyết áp tâm thu (mmHg)")
      .replace(/\bDIA_BP\b/g, "Huyết áp tâm trương (mmHg)")
      .replace(/\bMedium\b/g, "Trung bình (Vùng xám)")
      .replace(/\bLow\b/g, "Thấp (An toàn)")
      .replace(/\bHigh\b/g, "Cao (Cần khám sớm)");
  }

  function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => el.remove(), 4200);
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
      const msg = (data && (data.detail || data.message)) || `Lỗi hệ thống (${res.status})`;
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

  // ---------------- Reusable Visual Components ----------------
  function renderRiskGaugeHtml(riskPct, thresholds) {
    const pct = Math.max(0, Math.min(100, Number(riskPct) || 0));
    const tLow = thresholds && thresholds.t_low ? Math.round(thresholds.t_low * 100) : 28;
    const tHigh = thresholds && thresholds.t_high ? Math.round(thresholds.t_high * 100) : 60;
    return `
      <div class="risk-gauge-wrap">
        <div class="risk-gauge-track">
          <div class="risk-gauge-tick" style="left:${tLow}%" title="Ngưỡng an toàn: ${tLow}%"></div>
          <div class="risk-gauge-tick" style="left:${tHigh}%" title="Ngưỡng nguy cơ cao: ${tHigh}%"></div>
          <div class="risk-gauge-pointer" style="left:${pct}%" title="Mức hiện tại: ${pct.toFixed(1)}%"></div>
        </div>
        <div class="risk-gauge-labels">
          <span>0% · An toàn</span>
          <span>Vùng xám (${tLow}%–${tHigh}%)</span>
          <span>100% · Cao</span>
        </div>
      </div>
    `;
  }

  function renderDominoDiagramHtml(assessment) {
    const predMap = Object.fromEntries((assessment.predictions || []).map((p) => [p.disease_type, p]));
    const c = predMap.Cardiovascular || { risk_percentage: 0, risk_level: "Low" };
    const d = predMap.Diabetes || { risk_percentage: 0, risk_level: "Low" };
    const k = predMap.CKD || { risk_percentage: 0, risk_level: "Low" };

    const tc = TIER_MAP[c.risk_level] || TIER_MAP.Medium;
    const td = TIER_MAP[d.risk_level] || TIER_MAP.Medium;
    const tk = TIER_MAP[k.risk_level] || TIER_MAP.Medium;

    const firstDomino = (assessment.predictions || []).find((p) => p.domino_insight && p.domino_insight.links);
    const links = (firstDomino && firstDomino.domino_insight.links) || [];

    const linkStrength = (from, to) => {
      const found = links.find((l) => l.from === from && l.to === to);
      if (!found) return "#94A3B8";
      return (STRENGTH_VN[found.strength] || STRENGTH_VN.Moderate).stroke;
    };

    const sCardioCkd = linkStrength("Cardiovascular", "CKD");
    const sDiabCkd = linkStrength("Diabetes", "CKD");
    const sCkdCardio = linkStrength("CKD", "Cardiovascular");
    const sCardioDiab = linkStrength("Cardiovascular", "Diabetes");

    return `
      <div class="domino-svg-card">
        <svg viewBox="0 0 420 205" class="domino-svg" role="img" aria-label="Sơ đồ liên kết Tim mạch - Thận - Chuyển hóa">
          <defs>
            <marker id="arr-high" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#DC2626" />
            </marker>
            <marker id="arr-mod" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#D97706" />
            </marker>
            <marker id="arr-low" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#0284C7" />
            </marker>
          </defs>

          <!-- Cardio -> CKD -->
          <path d="M 248 64 Q 308 88 318 124" fill="none" stroke="${sCardioCkd}" stroke-width="2.5" marker-end="url(#arr-${sCardioCkd === '#DC2626' ? 'high' : sCardioCkd === '#D97706' ? 'mod' : 'low'})" />
          <!-- CKD -> Cardio -->
          <path d="M 294 128 Q 252 104 234 72" fill="none" stroke="${sCkdCardio}" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#arr-${sCkdCardio === '#DC2626' ? 'high' : sCkdCardio === '#D97706' ? 'mod' : 'low'})" />
          <!-- Diabetes -> CKD -->
          <path d="M 162 158 L 254 158" fill="none" stroke="${sDiabCkd}" stroke-width="2.5" marker-end="url(#arr-${sDiabCkd === '#DC2626' ? 'high' : sDiabCkd === '#D97706' ? 'mod' : 'low'})" />
          <!-- Cardio <-> Diabetes -->
          <path d="M 172 64 Q 116 90 104 124" fill="none" stroke="${sCardioDiab}" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#arr-low)" />

          <!-- Node 1: Tim mạch (Top) -->
          <rect x="135" y="10" width="150" height="58" rx="14" fill="${tc.bg}" stroke="${tc.color}" stroke-width="2" />
          <text x="210" y="34" text-anchor="middle" font-size="13" font-weight="700" fill="#0F172A">Tim mạch</text>
          <text x="210" y="54" text-anchor="middle" font-size="14" font-weight="700" fill="${tc.color}">${c.risk_percentage.toFixed(1)}% · ${tc.short}</text>

          <!-- Node 2: Chuyển hóa / Tiểu đường (Bottom Left) -->
          <rect x="14" y="128" width="148" height="62" rx="14" fill="${td.bg}" stroke="${td.color}" stroke-width="2" />
          <text x="88" y="152" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F172A">Chuyển hóa / Tiểu đường</text>
          <text x="88" y="174" text-anchor="middle" font-size="14" font-weight="700" fill="${td.color}">${d.risk_percentage.toFixed(1)}% · ${td.short}</text>

          <!-- Node 3: Thận (Bottom Right) -->
          <rect x="258" y="128" width="148" height="62" rx="14" fill="${tk.bg}" stroke="${tk.color}" stroke-width="2" />
          <text x="332" y="152" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F172A">Chức năng Thận</text>
          <text x="332" y="174" text-anchor="middle" font-size="14" font-weight="700" fill="${tk.color}">${k.risk_percentage.toFixed(1)}% · ${tk.short}</text>
        </svg>
      </div>
    `;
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
    document.getElementById("portal-role-label").textContent = isAdmin ? "Cổng Quản trị Hệ thống" : "Cổng Sức khỏe Cá nhân";
    document.getElementById("user-nav").classList.toggle("hidden", isAdmin);
    document.getElementById("admin-nav").classList.toggle("hidden", !isAdmin);

    state.indicators = await apiFetch("/api/indicators");
    state.indicatorsByCode = Object.fromEntries(state.indicators.map((i) => [i.indicator_code, i]));

    if (isAdmin) {
      document.getElementById("topbar-patient-code").textContent = "QUẢN TRỊ VIÊN";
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
    document.getElementById("topbar-patient-code").textContent = `Hồ sơ: ${profile.patient_code || "BN-2026"}`;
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
      cardsEl.innerHTML = `<div class="card">Chưa có kỳ kiểm tra nào. Hãy vào mục <strong>Phân tích Nguy cơ Sức khỏe</strong> để thực hiện lần đo đầu tiên.</div>`;
      dominoEl.innerHTML = `<p class="muted">Chưa có dữ liệu liên kết Tim mạch – Thận – Chuyển hóa.</p>`;
      tbody.innerHTML = `<tr><td colspan="7" class="muted">Chưa có lịch sử kiểm tra.</td></tr>`;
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
            ? "Kỳ kiểm tra đầu tiên"
            : `${p.change_from_last_month > 0 ? "Tăng +" : "Giảm "}${p.change_from_last_month.toFixed(1)}% so với kỳ trước`;
        const uncText =
          p.risk_max_uncertainty > p.risk_min_uncertainty
            ? `Khoảng dao động do thiếu xét nghiệm: [${p.risk_min_uncertainty.toFixed(1)}% – ${p.risk_max_uncertainty.toFixed(1)}%]`
            : `Đầy đủ chỉ số xét nghiệm (độ tin cậy cao)`;
        const modelTooltip = p.model_name ? `Mô hình nội bộ: ${p.model_name}` : "Mô hình sàng lọc hiệu chỉnh";
        return `
          <div class="risk-card ${tier.cls}">
            <div class="risk-card-top">
              <div class="risk-title-wrap">
                <strong>${esc(DISEASE_LABELS[disease])}</strong>
                <span class="model-info-dot" title="${esc(modelTooltip)}">i</span>
              </div>
              <span class="badge ${tier.badge}">${esc(tier.label)}</span>
            </div>
            <div class="risk-value-row">
              <div class="risk-pct ${tier.cls}">${p.risk_percentage.toFixed(1)}%</div>
              <span class="muted">${esc(delta)}</span>
            </div>
            ${renderRiskGaugeHtml(p.risk_percentage, p.thresholds)}
            <div class="risk-meta-line">${esc(uncText)}</div>
          </div>
        `;
      })
      .join("");

    renderTrendChart();

    const firstPredWithDomino = latest.predictions.find((p) => p.domino_insight && p.domino_insight.summary);
    const domino = (firstPredWithDomino && firstPredWithDomino.domino_insight) || {};
    const links = domino.links || [];

    dominoEl.innerHTML = `
      ${renderDominoDiagramHtml(latest)}
      ${links
        .map((lk) => {
          const st = STRENGTH_VN[lk.strength] || STRENGTH_VN.Moderate;
          return `
            <div class="domino-link">
              <strong>${esc(DISEASE_LABELS[lk.from] || lk.from)} → ${esc(DISEASE_LABELS[lk.to] || lk.to)}</strong>
              <span class="badge ${st.badge}">${esc(st.label)}</span>
              <div class="muted">Yếu tố dẫn truyền: ${esc(localizeText(lk.driver))}</div>
              ${lk.mechanism ? `<div>${esc(localizeText(lk.mechanism))}</div>` : ""}
            </div>
          `;
        })
        .join("")}
      <div class="medical-disclaimer-inline">${esc(latest.disclaimer)}</div>
    `;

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
                Xem giải thích &amp; Lối sống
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
    return `<span class="badge ${tier.badge}">${pred.risk_percentage.toFixed(1)}% · ${esc(tier.short)}</span>`;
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
            label: "Bệnh lý Tim mạch (%)",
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
            label: "Bệnh thận mạn (%)",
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
          y: { beginAtZero: true, max: 100, title: { display: true, text: "Mức độ nguy cơ (%)" } },
        },
      },
    });
  }

  // ---------------- Tab 2: 3-Step Health Assessment ----------------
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
      ["Mã hồ sơ bệnh nhân", p.patient_code],
      ["Độ tuổi", `${p.age} tuổi`],
      ["Giới tính", vnEnum(p.gender)],
      ["Chiều cao / Cân nặng", `${p.height_cm || "-"} cm / ${p.weight_kg || "-"} kg`],
      ["Chỉ số khối cơ thể (BMI)", p.bmi ? `${p.bmi} (${p.bmi_wpro?.category || ""})` : "-"],
      ["Tiền sử gia đình mắc bệnh tim", p.family_history_cardio ? "Có" : "Không"],
      ["Tiền sử gia đình tiểu đường", p.family_history_diabetes ? "Có" : "Không"],
      ["Hút thuốc / Vận động", `${vnSmoking(p.smoking_status)} · ${vnActivity(p.physical_activity_level)}`],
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
          const labelVn = FEATURE_VN_MAP[code] || ind.indicator_name || code;
          return `
            <div class="lab-field">
              <div class="lab-field-head">
                <label for="lab-${code}">${esc(labelVn)}</label>
                <span class="badge badge-neutral" id="status-badge-${code}">Chưa nhập</span>
              </div>
              <div class="lab-input-row">
                <input
                  type="number"
                  step="any"
                  id="lab-${code}"
                  data-code="${code}"
                  value="${esc(defVal)}"
                  placeholder="Chuẩn: ${ind.normal_min ?? "-"}–${ind.normal_max ?? "-"}"
                />
                <span class="lab-unit-tag">${esc(ind.unit || "")}</span>
              </div>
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
      const badge = document.getElementById(`status-badge-${code}`);
      const ind = state.indicatorsByCode[code];
      if (!inp || !hint || !ind || !badge) return;

      inp.classList.remove("input-error");
      if (val === null) {
        badge.className = "badge badge-neutral";
        badge.textContent = "Chưa nhập";
        hint.className = "field-hint muted";
        hint.textContent = "Để trống: ước lượng tự động từ hồ sơ tương đồng";
        return;
      }
      if (!Number.isFinite(val) || val < ind.valid_min || val > ind.valid_max) {
        inp.classList.add("input-error");
        badge.className = "badge badge-danger";
        badge.textContent = "Lỗi biên sinh học";
        hint.className = "field-hint hint-error";
        hint.textContent = `Chỉ số phải nằm trong [${ind.valid_min} – ${ind.valid_max}]`;
        hasError = true;
        errors.push(`${vnFeatureName(code)} ngoài biên hợp lệ [${ind.valid_min}, ${ind.valid_max}]`);
        return;
      }

      if (code === "EGFR") {
        if (val < ind.normal_min) {
          badge.className = "badge badge-warn";
          badge.textContent = "Thấp hơn ngưỡng";
          hint.className = "field-hint hint-warn";
          hint.textContent = `Dưới mức tham chiếu (>= ${ind.normal_min})`;
        } else {
          badge.className = "badge badge-safe";
          badge.textContent = "Bình thường";
          hint.className = "field-hint hint-normal";
          hint.textContent = "Trong ngưỡng tham chiếu an toàn";
        }
      } else if (val > ind.normal_max) {
        badge.className = "badge badge-warn";
        badge.textContent = "Cao hơn ngưỡng";
        hint.className = "field-hint hint-warn";
        hint.textContent = `Vượt ngưỡng bình thường (${ind.normal_min}–${ind.normal_max})`;
      } else if (val < ind.normal_min) {
        badge.className = "badge badge-warn";
        badge.textContent = "Thấp hơn ngưỡng";
        hint.className = "field-hint hint-warn";
        hint.textContent = `Thấp hơn ngưỡng bình thường (${ind.normal_min}–${ind.normal_max})`;
      } else {
        badge.className = "badge badge-safe";
        badge.textContent = "Bình thường";
        hint.className = "field-hint hint-normal";
        hint.textContent = "Trong ngưỡng tham chiếu an toàn";
      }
    });

    if (metrics.SYS_BP !== null && metrics.DIA_BP !== null && metrics.SYS_BP <= metrics.DIA_BP) {
      document.getElementById("lab-SYS_BP").classList.add("input-error");
      document.getElementById("lab-DIA_BP").classList.add("input-error");
      document.getElementById("status-badge-SYS_BP").className = "badge badge-danger";
      document.getElementById("status-badge-SYS_BP").textContent = "Sai huyết áp";
      document.getElementById("hint-SYS_BP").className = "field-hint hint-error";
      document.getElementById("hint-SYS_BP").textContent = "Huyết áp tâm thu phải lớn hơn tâm trương";
      hasError = true;
      errors.push("Huyết áp tâm thu (mmHg) phải lớn hơn huyết áp tâm trương (mmHg).");
    }

    const previewEl = document.getElementById("egfr-auto-preview");
    if (metrics.EGFR === null && metrics.CREATININ !== null && !hasError) {
      const egfrEst = computeEgfrCkdEpi2021(metrics.CREATININ, state.profile?.age || 45, state.profile?.gender || "Male");
      if (egfrEst !== null) {
        previewEl.classList.remove("hidden");
        previewEl.textContent = `Tự động tính Độ lọc cầu thận (eGFR chuẩn CKD-EPI 2021): ${egfrEst} mL/min/1.73m²`;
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
    showToast("Đã điền nhanh ca mẫu điển hình (tự động tính Độ lọc cầu thận eGFR).", "info");
  }

  function clearSpecializedLabs() {
    ["GLUCOSE", "HBA1C", "CHOLESTEROL", "TRIGLYCERIDE", "CREATININ", "EGFR", "ALBUMIN_ACR", "BUN"].forEach((code) => {
      const inp = document.getElementById(`lab-${code}`);
      if (inp) inp.value = "";
    });
    validateStep2Realtime();
    showToast("Đã xóa trắng các chỉ số xét nghiệm chuyên sâu để kiểm thử trường hợp thiếu dữ liệu.", "warning");
  }

  function renderStep3Review() {
    const metrics = collectLabValues();
    const entries = Object.entries(metrics).map(([code, val]) => {
      const ind = state.indicatorsByCode[code];
      return [
        vnFeatureName(code),
        val === null ? "Chưa nhập (ước lượng tự động)" : `${val} ${ind?.unit || ""}`,
      ];
    });
    document.getElementById("step3-review-box").innerHTML = entries
      .map(([k, v]) => `<div class="summary-kv"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`)
      .join("");
  }

  async function runMlInference() {
    if (!validateStep2Realtime()) {
      showToast("Vui lòng kiểm tra lại các chỉ số đang báo đỏ ở Bước 2.", "error");
      setStepperStep(2);
      return;
    }
    const btn = document.getElementById("btn-run-ml-inference");
    btn.disabled = true;
    btn.textContent = "Đang phân tích nguy cơ sức khỏe...";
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
      showToast("Hoàn tất Phân tích Nguy cơ Sức khỏe!", "success");
      activateTab("tab-xai");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Thực hiện Phân tích Nguy cơ Sức khỏe";
    }
  }

  // ---------------- Tab 3: XAI & Lifestyle Improvement Simulator ----------------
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
      document.getElementById("xai-disease-cards").innerHTML = `<div class="card">Chưa có kỳ kiểm tra nào.</div>`;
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
        const modelTooltip = p.model_name ? `Mô hình nội bộ: ${p.model_name}` : "Mô hình sàng lọc hiệu chỉnh";
        return `
          <div class="risk-card ${tier.cls}">
            <div class="risk-card-top">
              <div class="risk-title-wrap">
                <strong>${esc(DISEASE_LABELS[disease])}</strong>
                <span class="model-info-dot" title="${esc(modelTooltip)}">i</span>
              </div>
              <span class="badge ${tier.badge}">${esc(tier.label)}</span>
            </div>
            <div class="risk-value-row">
              <div class="risk-pct ${tier.cls}">${p.risk_percentage.toFixed(1)}%</div>
              <span class="badge badge-info">Độ bất định: ${esc(uLevel)} (${spread.toFixed(1)}%)</span>
            </div>
            ${renderRiskGaugeHtml(p.risk_percentage, det.thresholds || p.thresholds)}
            <div class="risk-meta-line">Khoảng dao động P10–P90: [${p.risk_min_uncertainty.toFixed(1)}% – ${p.risk_max_uncertainty.toFixed(1)}%]</div>
            ${
              topMissing
                ? `<div class="auto-preview-box">Khuyến nghị xét nghiệm bổ sung ưu tiên số 1: ${esc(vnFeatureName(topMissing.feature || topMissing.indicator_code))} (ảnh hưởng ±${topMissing.swing_percentage}%)</div>`
                : `<div class="risk-meta-line">Đầy đủ dữ liệu xét nghiệm cốt lõi.</div>`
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

    document.getElementById("shap-chart-title").textContent = `Yếu tố ảnh hưởng — ${DISEASE_LABELS[disease]}`;

    if (typeof Chart !== "undefined") {
      const canvas = document.getElementById("chart-shap-bars");
      if (state.charts.shap) state.charts.shap.destroy();
      const topShap = shapList.slice(0, 10);
      state.charts.shap = new Chart(canvas.getContext("2d"), {
        type: "bar",
        data: {
          labels: topShap.map((s) => {
            const key = s.feature || s.indicator_code;
            const vn = FEATURE_VN_MAP[key] || s.feature_name || s.indicator_name || key;
            return `${vn} (${s.snapshot_value})`;
          }),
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
            x: { title: { display: true, text: "Tác động (+/- %) lên điểm nguy cơ sàng lọc" } },
          },
          plugins: { legend: { display: false } },
        },
      });
    }

    const narBox = document.getElementById("xai-narration-box");
    if (!pred) {
      narBox.innerHTML = `<p class="muted">Không có dữ liệu diễn giải cho nhóm bệnh này.</p>`;
      return;
    }
    const domino = pred.domino_insight || {};
    narBox.innerHTML = `
      <div>
        <strong>Nhận định tổng hợp:</strong>
        <p>${esc(localizeText(pred.medical_narration))}</p>
      </div>
      <div>
        <strong>Khuyến nghị theo dõi &amp; chăm sóc:</strong>
        <ul class="rec-list">${(pred.recommendations || []).map((r) => `<li>${esc(localizeText(r))}</li>`).join("")}</ul>
      </div>
      <div>
        <strong>Liên kết Tim mạch – Thận – Chuyển hóa:</strong>
        <p>${esc(localizeText(domino.summary || ""))}</p>
      </div>
      <div class="medical-disclaimer-inline">${esc(assessment.disclaimer)}</div>
    `;
  }

  function buildWhatIfHeroSentence(res) {
    const diseaseVn = DISEASE_LABELS[res.disease_type] || res.disease_type;
    const basePct = res.baseline_risk_percentage.toFixed(1);
    const simPct = res.simulated_risk_percentage.toFixed(1);
    const targetTier = TIER_MAP[res.simulated_risk_level] || TIER_MAP.Medium;

    const actionPhrases = (res.recommended_changes || [])
      .filter((c) => c.field !== "BMI")
      .slice(0, 3)
      .map((c) => {
        if (c.field === "WeightKg") {
          const diff = Math.round((Number(c.from) - Number(c.to)) * 10) / 10;
          return diff > 0 ? `giảm ${diff} kg cân nặng (về ${c.to} kg)` : `điều chỉnh cân nặng về ${c.to} kg`;
        }
        if (c.field === "SYS_BP") return `hạ huyết áp tâm thu về ${c.to} mmHg`;
        if (c.field === "DIA_BP") return `hạ huyết áp tâm trương về ${c.to} mmHg`;
        if (c.field === "GLUCOSE") return `giảm đường huyết lúc đói về ${c.to} mmol/L`;
        if (c.field === "HBA1C") return `đưa HbA1c về ${c.to}%`;
        if (c.field === "CHOLESTEROL") return `giảm Cholesterol toàn phần về ${c.to} mmol/L`;
        if (c.field === "TRIGLYCERIDE") return `giảm mỡ máu Triglyceride về ${c.to} mmol/L`;
        if (c.field === "SMOKING_CODE") return `chuyển tình trạng hút thuốc sang "${vnSmoking(c.to)}"`;
        if (c.field === "ACTIVITY_CODE") return `nâng mức vận động lên "${vnActivity(c.to)}"`;
        return `điều chỉnh ${vnFeatureName(c.field)} về ${c.to}`;
      });

    if (!actionPhrases.length) {
      return `Các chỉ số hiện tại của bạn đã gần mức tối ưu cho ${diseaseVn} (${basePct}% — ${targetTier.label}).`;
    }
    const actionsText = actionPhrases.join(" và ");
    if (res.simulated_risk_percentage < res.baseline_risk_percentage) {
      const safeNote = res.target_achieved ? " — về vùng An toàn" : ` — chuyển sang mức ${targetTier.label}`;
      return `Nếu ${actionsText}, nguy cơ ${diseaseVn} dự kiến giảm từ <strong>${basePct}%</strong> xuống <strong>${simPct}%</strong>${safeNote}.`;
    }
    return `Với thay đổi ${actionsText}, nguy cơ ${diseaseVn} dự kiến ở mức <strong>${simPct}%</strong> (${targetTier.label}).`;
  }

  function renderWhatIfControls(assessment) {
    const p = state.profile || {};
    document.getElementById("whatif-locked-badges").innerHTML = `
      <span class="badge badge-info">Yếu tố cố định · Độ tuổi: ${esc(p.age)} tuổi</span>
      <span class="badge badge-info">Giới tính: ${esc(vnEnum(p.gender))}</span>
      <span class="badge badge-info">Tiền sử gia đình mắc bệnh tim: ${p.family_history_cardio ? "Có" : "Không"}</span>
      <span class="badge badge-info">Tiền sử gia đình tiểu đường: ${p.family_history_diabetes ? "Có" : "Không"}</span>
    `;

    const mMap = Object.fromEntries((assessment.metrics || []).map((m) => [m.indicator_code, m.metric_value]));
    const sliders = [
      { key: "WeightKg", label: "Cân nặng (kg)", min: 40, max: 140, step: 0.5, val: assessment.current_weight_kg || p.weight_kg || 75 },
      { key: "SYS_BP", label: "Huyết áp tâm thu (mmHg)", min: 90, max: 200, step: 1, val: mMap.SYS_BP || 130 },
      { key: "DIA_BP", label: "Huyết áp tâm trương (mmHg)", min: 55, max: 120, step: 1, val: mMap.DIA_BP || 82 },
      { key: "GLUCOSE", label: "Đường huyết lúc đói (mmol/L)", min: 3.8, max: 16, step: 0.1, val: mMap.GLUCOSE || 5.8 },
      { key: "HBA1C", label: "Chỉ số đường huyết HbA1c (%)", min: 4.2, max: 12, step: 0.1, val: mMap.HBA1C || 5.9 },
      { key: "CHOLESTEROL", label: "Cholesterol toàn phần (mmol/L)", min: 2.8, max: 10, step: 0.1, val: mMap.CHOLESTEROL || 5.3 },
      { key: "TRIGLYCERIDE", label: "Mỡ máu Triglyceride (mmol/L)", min: 0.4, max: 8, step: 0.1, val: mMap.TRIGLYCERIDE || 1.8 },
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
        <div class="slider-label-row"><label for="wi-SmokingStatus">Tình trạng hút thuốc</label></div>
        <select id="wi-SmokingStatus">
          <option value="Never" ${p.smoking_status === "Never" ? "selected" : ""}>Không hút</option>
          <option value="Former" ${p.smoking_status === "Former" ? "selected" : ""}>Đã bỏ thuốc</option>
          <option value="Current" ${p.smoking_status === "Current" ? "selected" : ""}>Đang hút thuốc</option>
        </select>
      </div>
      <div class="slider-item">
        <div class="slider-label-row"><label for="wi-PhysicalActivityLevel">Mức độ vận động</label></div>
        <select id="wi-PhysicalActivityLevel">
          <option value="Sedentary" ${p.physical_activity_level === "Sedentary" ? "selected" : ""}>Ít vận động</option>
          <option value="Moderate" ${p.physical_activity_level === "Moderate" ? "selected" : ""}>Vận động trung bình</option>
          <option value="Active" ${p.physical_activity_level === "Active" ? "selected" : ""}>Vận động tích cực</option>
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

      // Highlighted Hero Callout Banner
      const heroEl = document.getElementById("whatif-hero-callout");
      heroEl.classList.remove("hidden", "neutral-hero");
      if (res.simulated_risk_percentage >= res.baseline_risk_percentage) {
        heroEl.classList.add("neutral-hero");
      }
      heroEl.innerHTML = `✨ <strong>Tóm tắt mô phỏng cải thiện:</strong> ${buildWhatIfHeroSentence(res)}`;

      if (typeof Chart !== "undefined") {
        const canvas = document.getElementById("chart-whatif-compare");
        if (state.charts.whatIf) state.charts.whatIf.destroy();
        state.charts.whatIf = new Chart(canvas.getContext("2d"), {
          type: "bar",
          data: {
            labels: ["Hiện tại", "Sau cải thiện lối sống", `Mốc an toàn (${res.target_threshold_low}%)`],
            datasets: [
              {
                label: "Mức độ nguy cơ (%)",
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
            .map((c) => {
              const fromTxt = c.field === "SMOKING_CODE" ? vnSmoking(c.from) : c.field === "ACTIVITY_CODE" ? vnActivity(c.from) : c.from;
              const toTxt = c.field === "SMOKING_CODE" ? vnSmoking(c.to) : c.field === "ACTIVITY_CODE" ? vnActivity(c.to) : c.to;
              return `<li><strong>${esc(vnFeatureName(c.field))}:</strong> ${esc(fromTxt)} → <strong>${esc(toTxt)}</strong></li>`;
            })
            .join("")}</ul>`
        : `<p class="muted">Các chỉ số hiện tại đã ở vùng gần tối ưu.</p>`;

      document.getElementById("whatif-result-summary").innerHTML = `
        <div><strong>Chế độ:</strong> ${res.mode === "auto_optimize" ? "Gợi ý lộ trình nỗ lực nhỏ nhất" : "Tùy chỉnh theo thanh trượt"} ·
          <strong>Thay đổi nguy cơ:</strong> ${res.baseline_risk_percentage}% → <strong>${res.simulated_risk_percentage}%</strong> (${res.risk_delta > 0 ? "+" : ""}${res.risk_delta}%)</div>
        <div class="muted">Đạt vùng An toàn (&lt; ${res.target_threshold_low}%): <strong>${res.target_achieved ? "Đạt" : "Cần cải thiện thêm"}</strong></div>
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
      badge.textContent = `BMI Châu Á: ${bmi} (${cat})`;
    } else {
      badge.textContent = "BMI: --";
    }
  }

  // ---------------- Tab 5: History & PDF Export ----------------
  function renderHistoryTable() {
    const tbody = document.getElementById("full-history-tbody");
    if (!state.assessments.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted">Chưa có kỳ kiểm tra nào.</td></tr>`;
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
              <button type="button" class="btn btn-outline btn-sm" onclick="window.__openAssessmentXai(${a.assessment_id})">Giải thích AI</button>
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
        <td>${esc(vnFeatureName(m.indicator_code || m.indicator_name))}</td>
        <td><strong>${m.metric_value}</strong> ${esc(m.unit || "")}</td>
        <td>${esc(vnEnum(m.evaluation_status))}</td>
      </tr>`
      )
      .join("");

    const predsHtml = (assessment.predictions || [])
      .map((pr) => {
        const tier = TIER_MAP[pr.risk_level] || TIER_MAP.Medium;
        const topShap = (pr.shap_explanations || [])
          .slice(0, 4)
          .map((s) => `${vnFeatureName(s.indicator_code || s.indicator_name)}: ${s.shap_percentage > 0 ? "+" : ""}${s.shap_percentage}%`)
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
          `<p><strong>${esc(DISEASE_LABELS[pr.disease_type])}:</strong> ${esc(localizeText(pr.medical_narration))}</p>`
      )
      .join("");

    host.innerHTML = `
      <div class="pdf-report">
        <h2>PHIẾU KẾT QUẢ SÀNG LỌC NGUY CƠ SỨC KHỎE HEALTHAI</h2>
        <p>Mã kỳ khám: <strong>${esc(assessment.assessment_code)}</strong> · Ngày kiểm tra: <strong>${esc(formatDateVN(assessment.assessment_date))}</strong></p>
        <hr />
        <p><strong>Họ và tên:</strong> ${esc(state.user?.full_name)} · <strong>Mã hồ sơ:</strong> ${esc(p.patient_code)} · <strong>Độ tuổi / Giới tính:</strong> ${esc(p.age)} / ${esc(vnEnum(p.gender))} · <strong>Chỉ số BMI (Châu Á):</strong> ${assessment.calculated_bmi || "-"} (${esc(assessment.bmi_wpro?.category || "-")})</p>
        <h3>1. Bảng chỉ số sinh tồn &amp; xét nghiệm</h3>
        <table><thead><tr><th>Chỉ số</th><th>Giá trị</th><th>Đánh giá</th></tr></thead><tbody>${metricsRows}</tbody></table>
        <h3>2. Kết quả phân tích nguy cơ &amp; Yếu tố ảnh hưởng</h3>
        <table><thead><tr><th>Nhóm bệnh</th><th>Mức nguy cơ [P10–P90]</th><th>Phân tầng</th><th>Yếu tố đóng góp nổi bật</th></tr></thead><tbody>${predsHtml}</tbody></table>
        <h3>3. Nhận định &amp; Khuyến nghị theo dõi</h3>
        ${recsHtml}
        <div style="margin-top:14px;padding:10px;border:1px solid #0284C7;background:#F0F9FF;">
          <strong>TUYÊN BỐ MIỄN TRỪ TRÁCH NHIỆM Y KHOA:</strong> ${esc(assessment.disclaimer)} Phiếu này được tạo tự động phục vụ theo dõi cá nhân, không có giá trị pháp lý thay thế văn bản chẩn đoán y khoa và không thay thế bác sĩ điều trị.
        </div>
      </div>
    `;

    if (typeof html2pdf !== "undefined") {
      try {
        await html2pdf()
          .set({
            margin: 10,
            filename: `HealthAI_BaoCao_${assessment.assessment_code}.pdf`,
            image: { type: "jpeg", quality: 0.96 },
            html2canvas: { scale: 2 },
            jsPDF: { unit: "mm", format: "a4", orientation: "portrait" },
          })
          .from(host.firstElementChild)
          .save();
        showToast("Đã xuất báo cáo y tế PDF thành công.", "success");
        return;
      } catch {
        // fallback below
      }
    }
    const win = window.open("", "_blank");
    if (win) {
      win.document.write(`<html><head><title>Báo cáo sức khỏe HealthAI</title></head><body>${host.innerHTML}</body></html>`);
      win.document.close();
      win.print();
    } else {
      showToast("Trình duyệt đang chặn cửa sổ in PDF.", "warning");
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
      <div class="kpi-card"><span>Tổng tài khoản</span><strong>${ov.total_users ?? 0}</strong></div>
      <div class="kpi-card"><span>Tổng lượt kiểm tra</span><strong>${ov.total_assessments ?? 0}</strong></div>
      <div class="kpi-card"><span>Mô hình đang hoạt động</span><strong>${ov.active_models_count ?? 0}/3</strong></div>
      <div class="kpi-card"><span>Điểm F2 / F1 Trung bình (Test)</span><strong>${((ov.avg_f2 || 0) * 100).toFixed(1)}% / ${((ov.avg_f1 || 0) * 100).toFixed(1)}%</strong></div>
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
          ...Object.entries(byGender).map(([g, v]) => [`Giới tính: ${vnEnum(g)}`, v]),
          ...Object.entries(byAge).map(([a, v]) => [`Nhóm tuổi: ${a}`, v]),
        ];
        return `
          <div class="fairness-card">
            <h4>${esc(DISEASE_LABELS[m.disease_type] || m.disease_type)}</h4>
            <table class="data-table">
              <thead><tr><th>Nhóm đối tượng</th><th>Số mẫu</th><th>Độ nhạy (Recall)</th><th>Precision</th></tr></thead>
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
      .map((m) => `<option value="${m.model_id}">${esc(DISEASE_LABELS[m.disease_type] || m.disease_type)} (${esc(m.model_name)})</option>`)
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
        <div class="cm-cell"><span>Dương tính đúng (TP)</span><strong style="color:var(--safe)">${cm.tp}</strong></div>
        <div class="cm-cell"><span>Dương tính giả (FP)</span><strong style="color:var(--warn)">${cm.fp}</strong></div>
        <div class="cm-cell"><span>Âm tính giả (FN)</span><strong style="color:var(--danger)">${cm.fn}</strong></div>
        <div class="cm-cell"><span>Âm tính đúng (TN)</span><strong>${cm.tn}</strong></div>
      `;

      if (typeof Chart !== "undefined") {
        const canvas = document.getElementById("chart-admin-tradeoff");
        if (state.charts.adminTradeoff) state.charts.adminTradeoff.destroy();
        state.charts.adminTradeoff = new Chart(canvas.getContext("2d"), {
          type: "bar",
          data: {
            labels: ["Độ nhạy Recall (Val)", "Precision (Val)", "F1-Score (Val)", "F2-Score (Val)"],
            datasets: [
              {
                label: "Chỉ số tập Thẩm định (%)",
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
      showToast("Đã lưu ngưỡng phân tầng & cập nhật Ma trận nhầm lẫn trên tập Validation!", "success");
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
            <td><span class="badge badge-info">${u.role === "Admin" ? "Quản trị viên" : "Bệnh nhân"}</span></td>
            <td><span class="badge ${isActive ? "badge-safe" : "badge-danger"}">${isActive ? "Hoạt động" : "Đang khóa"}</span></td>
            <td>${esc(formatDateVN(u.created_at))}</td>
            <td>
              <button type="button" class="btn btn-outline btn-sm" onclick="window.__adminUpdateUser(${u.user_id}, {status: '${nextStatus}'})">
                ${isActive ? "Khóa TK" : "Mở khóa"}
              </button>
              <button type="button" class="btn btn-outline btn-sm" onclick="window.__adminUpdateUser(${u.user_id}, {role: '${nextRole}'})">
                Đổi thành ${nextRole === "Admin" ? "Quản trị" : "Bệnh nhân"}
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
        showToast("Một số chỉ số chưa hợp lệ. Vui lòng kiểm tra mục báo đỏ.", "error");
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
        showToast("Đã lưu cập nhật Hồ sơ sức khỏe!", "success");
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
