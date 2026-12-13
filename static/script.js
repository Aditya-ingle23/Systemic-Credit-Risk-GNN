(() => {
  const form = document.getElementById("riskForm");
  const submitBtn = document.getElementById("submitBtn");
  const errorNote = document.getElementById("errorNote");
  const verdict = document.getElementById("verdict");

  const ageInput = document.getElementById("person_age");
  const globalCurrencyInput = document.getElementById("global_currency");
  const incomeCurrencyInput = document.getElementById("income_currency");
  const incomeCurrencyHint = document.getElementById("incomeCurrencyHint");
  const incomeInput = document.getElementById("person_income");
  const homeInput = document.getElementById("person_home_ownership");
  const empInput = document.getElementById("person_emp_length");
  const intentInput = document.getElementById("loan_intent");
  const gradeInput = document.getElementById("loan_grade");
  const currencyInput = document.getElementById("loan_currency");
  const currencyHint = document.getElementById("loanCurrencyHint");
  const amountInput = document.getElementById("loan_amnt");
  const rateInput = document.getElementById("loan_int_rate");
  const percentInput = document.getElementById("loan_percent_income");
  const defaultInput = document.getElementById("cb_person_default_on_file");
  const credHistInput = document.getElementById("cb_person_cred_hist_length");

  const presetLowBtn = document.getElementById("presetLow");
  const presetHighBtn = document.getElementById("presetHigh");

  const gaugeFill = document.getElementById("gaugeFill");
  const gaugeThreshold = document.getElementById("gaugeThreshold");
  const probNumber = document.getElementById("probNumber");
  const stampBadge = document.getElementById("stampBadge");
  const stampText = document.getElementById("stampText");

  const factProb = document.getElementById("factProb");
  const factThreshold = document.getElementById("factThreshold");
  const factResult = document.getElementById("factResult");

  const shapSummary = document.getElementById("shapSummary");
  const shapBars = document.getElementById("shapBars");

  const apiDot = document.getElementById("apiDot");
  const apiStatusText = document.getElementById("apiStatusText");

  const GAUGE_CIRCUMFERENCE = 540.35; // 2 * PI * 86

  const CURRENCY_CONFIG = {
    USD: { symbol: "$", toUsd: 1.0, label: "USD" },
    INR: { symbol: "₹", toUsd: 1.0 / 85.0, label: "INR" },
    EUR: { symbol: "€", toUsd: 1.09, label: "EUR" },
    GBP: { symbol: "£", toUsd: 1.27, label: "GBP" },
  };
  let previousIncomeCurrency = incomeCurrencyInput.value || "USD";
  let previousLoanCurrency = currencyInput.value || "USD";

  function formatConvertedAmount(usdAmount, targetCurrency) {
    const cfg = CURRENCY_CONFIG[targetCurrency] || CURRENCY_CONFIG.USD;
    const converted = usdAmount / cfg.toUsd;
    return targetCurrency === "INR"
      ? Math.round(converted)
      : Math.round(converted * 100) / 100;
  }

  function updateCurrencyHint(inputEl, currencySelect, hintEl) {
    const currency = currencySelect.value;
    const cfg = CURRENCY_CONFIG[currency] || CURRENCY_CONFIG.USD;
    const rawAmount = parseFloat(inputEl.value);
    if (currency === "USD" || !Number.isFinite(rawAmount) || rawAmount <= 0) {
      hintEl.hidden = true;
      hintEl.textContent = "";
      return;
    }
    const usdAmount = rawAmount * cfg.toUsd;
    hintEl.textContent = `Converted to ~$${Math.round(usdAmount).toLocaleString()} USD for model scoring (1 USD ≈ ${cfg.symbol}${(1 / cfg.toUsd).toFixed(2)}).`;
    hintEl.hidden = false;
  }

  function recalcPercent() {
    const income = parseFloat(incomeInput.value);
    const amount = parseFloat(amountInput.value);
    const incomeCfg = CURRENCY_CONFIG[incomeCurrencyInput.value] || CURRENCY_CONFIG.USD;
    const loanCfg = CURRENCY_CONFIG[currencyInput.value] || CURRENCY_CONFIG.USD;
    if (Number.isFinite(income) && income > 0 && Number.isFinite(amount) && amount >= 0) {
      const incomeUsd = income * incomeCfg.toUsd;
      const amountUsd = amount * loanCfg.toUsd;
      const ratio = Math.min(1, Math.max(0, amountUsd / incomeUsd));
      percentInput.value = ratio.toFixed(2);
    }
    updateCurrencyHint(incomeInput, incomeCurrencyInput, incomeCurrencyHint);
    updateCurrencyHint(amountInput, currencyInput, currencyHint);
  }

  function switchFieldCurrency(inputEl, prevCurrency, nextCurrency) {
    const prevCfg = CURRENCY_CONFIG[prevCurrency] || CURRENCY_CONFIG.USD;
    const currentAmount = parseFloat(inputEl.value);
    if (Number.isFinite(currentAmount) && currentAmount > 0) {
      const usdAmount = currentAmount * prevCfg.toUsd;
      inputEl.value = formatConvertedAmount(usdAmount, nextCurrency);
    }
  }

  function syncGlobalCurrencySelect() {
    if (incomeCurrencyInput.value === currencyInput.value) {
      globalCurrencyInput.value = incomeCurrencyInput.value;
    }
  }

  globalCurrencyInput.addEventListener("change", () => {
    const targetCurrency = globalCurrencyInput.value;
    if (incomeCurrencyInput.value !== targetCurrency) {
      switchFieldCurrency(incomeInput, previousIncomeCurrency, targetCurrency);
      incomeCurrencyInput.value = targetCurrency;
      previousIncomeCurrency = targetCurrency;
    }
    if (currencyInput.value !== targetCurrency) {
      switchFieldCurrency(amountInput, previousLoanCurrency, targetCurrency);
      currencyInput.value = targetCurrency;
      previousLoanCurrency = targetCurrency;
    }
    recalcPercent();
  });

  incomeCurrencyInput.addEventListener("change", () => {
    const nextCurrency = incomeCurrencyInput.value;
    switchFieldCurrency(incomeInput, previousIncomeCurrency, nextCurrency);
    previousIncomeCurrency = nextCurrency;
    syncGlobalCurrencySelect();
    recalcPercent();
  });

  currencyInput.addEventListener("change", () => {
    const nextCurrency = currencyInput.value;
    switchFieldCurrency(amountInput, previousLoanCurrency, nextCurrency);
    previousLoanCurrency = nextCurrency;
    syncGlobalCurrencySelect();
    recalcPercent();
  });

  incomeInput.addEventListener("input", recalcPercent);
  amountInput.addEventListener("input", recalcPercent);
  recalcPercent();

  function applyPreset(values) {
    const activeIncomeCurrency = incomeCurrencyInput.value || "USD";
    const activeLoanCurrency = currencyInput.value || "USD";
    ageInput.value = values.person_age;
    incomeInput.value = formatConvertedAmount(values.person_income, activeIncomeCurrency);
    homeInput.value = values.person_home_ownership;
    empInput.value = values.person_emp_length;
    intentInput.value = values.loan_intent;
    gradeInput.value = values.loan_grade;
    amountInput.value = formatConvertedAmount(values.loan_amnt, activeLoanCurrency);
    rateInput.value = values.loan_int_rate;
    defaultInput.value = values.cb_person_default_on_file;
    credHistInput.value = values.cb_person_cred_hist_length;
    recalcPercent();
    clearError();
  }

  presetLowBtn.addEventListener("click", () =>
    applyPreset({
      person_age: 32,
      person_income: 75000,
      person_home_ownership: "OWN",
      person_emp_length: 8,
      loan_intent: "EDUCATION",
      loan_grade: "A",
      loan_amnt: 8000,
      loan_int_rate: 7.5,
      cb_person_default_on_file: "N",
      cb_person_cred_hist_length: 7,
    })
  );

  presetHighBtn.addEventListener("click", () =>
    applyPreset({
      person_age: 23,
      person_income: 28000,
      person_home_ownership: "RENT",
      person_emp_length: 1,
      loan_intent: "DEBTCONSOLIDATION",
      loan_grade: "E",
      loan_amnt: 16000,
      loan_int_rate: 17.5,
      cb_person_default_on_file: "Y",
      cb_person_cred_hist_length: 2,
    })
  );

  // Check backend readiness via /health
  fetch("/health", { method: "GET" })
    .then((res) => (res.ok ? res.json() : Promise.reject(new Error("bad status"))))
    .then((info) => {
      if (!info.model_loaded) throw new Error("model not loaded");
      apiDot.classList.add("ok");
      apiStatusText.textContent = "model ready";
    })
    .catch(() => {
      apiDot.classList.add("down");
      apiStatusText.textContent = "service unreachable";
    });

  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitBtn.classList.toggle("loading", isLoading);
    submitBtn.querySelector(".btn-label").textContent = isLoading
      ? "Calculating SHAP…"
      : "Assess Risk & Explain";
  }

  function showError(message) {
    errorNote.textContent = message;
    errorNote.hidden = false;
  }

  function clearError() {
    errorNote.hidden = true;
    errorNote.textContent = "";
  }

  function formatFieldValue(feature, value, currencies = {}) {
    if (value === null || value === undefined) return "Missing";
    if (feature === "person_income") {
      const cfg = CURRENCY_CONFIG[currencies.incomeCurrency || incomeCurrencyInput.value] || CURRENCY_CONFIG.USD;
      return `${cfg.symbol}${Number(value).toLocaleString()}`;
    }
    if (feature === "loan_amnt") {
      const cfg = CURRENCY_CONFIG[currencies.loanCurrency || currencyInput.value] || CURRENCY_CONFIG.USD;
      return `${cfg.symbol}${Number(value).toLocaleString()}`;
    }
    if (feature === "loan_int_rate") return `${value}%`;
    if (feature === "person_age" || feature === "person_emp_length" || feature === "cb_person_cred_hist_length") {
      return `${value} yrs`;
    }
    return String(value);
  }

  function validatePayload() {
    const person_age = parseInt(ageInput.value, 10);
    const person_income = parseFloat(incomeInput.value);
    const person_emp_length = parseFloat(empInput.value);
    const loan_amnt = parseFloat(amountInput.value);
    const loan_int_rate = parseFloat(rateInput.value);
    const loan_percent_income = parseFloat(percentInput.value);
    const cb_person_cred_hist_length = parseInt(credHistInput.value, 10);

    if (!Number.isInteger(person_age) || person_age < 18 || person_age > 100) {
      throw new Error("Age must be a whole number between 18 and 100.");
    }
    if (!Number.isFinite(person_income) || person_income <= 0) {
      throw new Error("Annual income must be greater than 0.");
    }
    if (!Number.isFinite(person_emp_length) || person_emp_length < 0 || person_emp_length > 60) {
      throw new Error("Employment length must be between 0 and 60 years.");
    }
    if (person_emp_length > person_age - 14) {
      throw new Error("Employment length cannot exceed applicant age minus 14 years.");
    }
    if (!Number.isFinite(loan_amnt) || loan_amnt <= 0) {
      throw new Error("Loan amount must be greater than 0.");
    }
    if (!Number.isFinite(loan_int_rate) || loan_int_rate <= 0 || loan_int_rate > 40) {
      throw new Error("Interest rate must be between 0.1% and 40%.");
    }
    if (!Number.isFinite(loan_percent_income) || loan_percent_income < 0 || loan_percent_income > 1) {
      throw new Error("Loan-to-income ratio must be between 0.00 and 1.00.");
    }
    if (!Number.isInteger(cb_person_cred_hist_length) || cb_person_cred_hist_length < 0 || cb_person_cred_hist_length > 60) {
      throw new Error("Credit history length must be between 0 and 60 years.");
    }

    return {
      person_age,
      income_currency: incomeCurrencyInput.value,
      person_income,
      person_home_ownership: homeInput.value,
      person_emp_length,
      loan_intent: intentInput.value,
      loan_grade: gradeInput.value,
      loan_currency: currencyInput.value,
      loan_amnt,
      loan_int_rate,
      loan_percent_income,
      cb_person_default_on_file: defaultInput.value,
      cb_person_cred_hist_length,
    };
  }

  function animateNumber(el, from, to, duration) {
    const start = performance.now();
    function tick(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const value = from + (to - from) * eased;
      el.textContent = value.toFixed(1);
      if (t < 1) requestAnimationFrame(tick);
      else el.textContent = to.toFixed(1);
    }
    requestAnimationFrame(tick);
  }

  function renderShap(contributions, currencies) {
    shapBars.replaceChildren();
    if (!Array.isArray(contributions) || contributions.length === 0) {
      shapSummary.textContent = "SHAP explanation unavailable for this prediction.";
      return;
    }

    const topPositive = contributions.find((c) => c.shap_value > 0);
    const topNegative = contributions.find((c) => c.shap_value < 0);
    const parts = [];
    if (topPositive) {
      parts.push(`Largest risk driver: ${topPositive.label} (${formatFieldValue(topPositive.feature, topPositive.value, currencies)})`);
    }
    if (topNegative) {
      parts.push(`Strongest protective factor: ${topNegative.label} (${formatFieldValue(topNegative.feature, topNegative.value, currencies)})`);
    }
    shapSummary.textContent = parts.join(" · ");

    const maxAbs = Math.max(
      0.01,
      ...contributions.map((item) => Math.abs(item.shap_value))
    );

    contributions.forEach((item) => {
      const row = document.createElement("div");
      row.className = "shap-row";

      const meta = document.createElement("div");
      meta.className = "shap-row__meta";

      const name = document.createElement("span");
      name.className = "shap-row__name";
      name.textContent = item.label;

      const val = document.createElement("span");
      val.className = "shap-row__val";
      val.textContent = formatFieldValue(item.feature, item.value, currencies);

      meta.append(name, val);

      const track = document.createElement("div");
      track.className = "shap-track";

      const negHalf = document.createElement("div");
      negHalf.className = "shap-half shap-half--neg";

      const posHalf = document.createElement("div");
      posHalf.className = "shap-half shap-half--pos";

      const pct = Math.min(100, (Math.abs(item.shap_value) / maxAbs) * 100);
      const bar = document.createElement("div");
      bar.className = item.shap_value >= 0 ? "shap-bar shap-bar--pos" : "shap-bar shap-bar--neg";
      bar.style.width = `${pct.toFixed(1)}%`;

      if (item.shap_value >= 0) {
        posHalf.appendChild(bar);
      } else {
        negHalf.appendChild(bar);
      }
      track.append(negHalf, posHalf);

      const score = document.createElement("span");
      score.className = item.shap_value >= 0 ? "shap-score shap-score--pos" : "shap-score shap-score--neg";
      const sign = item.shap_value >= 0 ? "+" : "";
      score.textContent = `${sign}${item.shap_value.toFixed(3)}`;

      row.append(meta, track, score);
      shapBars.appendChild(row);
    });
  }

  function renderVerdict(data) {
    const probabilityPct = data.default_probability * 100;
    const thresholdPct = data.threshold * 100;
    const isHighRisk = data.default_prediction === 1;

    verdict.hidden = false;
    verdict.scrollIntoView({ behavior: "smooth", block: "nearest" });

    const offset = GAUGE_CIRCUMFERENCE * (1 - probabilityPct / 100);
    gaugeFill.style.stroke = isHighRisk ? "var(--risk-red)" : "var(--risk-green)";
    requestAnimationFrame(() => {
      gaugeFill.style.strokeDashoffset = offset;
    });

    gaugeThreshold.style.transform = `rotate(${thresholdPct * 3.6}deg)`;
    animateNumber(probNumber, 0, probabilityPct, 800);

    stampBadge.classList.remove("stamp--in", "risk-high");
    void stampBadge.offsetWidth;
    if (isHighRisk) {
      stampBadge.classList.add("risk-high");
      stampText.textContent = "HIGH RISK";
    } else {
      stampText.textContent = "LOW RISK";
    }
    requestAnimationFrame(() => stampBadge.classList.add("stamp--in"));

    factProb.textContent = `${probabilityPct.toFixed(1)}%`;
    factThreshold.textContent = `${thresholdPct.toFixed(1)}%`;
    factResult.textContent = data.Result;

    renderShap(data.shap_contributions, {
      incomeCurrency: data.income_currency,
      loanCurrency: data.loan_currency,
    });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();

    let payload;
    try {
      payload = validatePayload();
    } catch (validationErr) {
      showError(validationErr.message);
      return;
    }

    setLoading(true);
    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const body = await res.json().catch(() => null);
        let detail = `HTTP ${res.status}`;
        if (body && Array.isArray(body.detail)) {
          detail = body.detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
        } else if (body && body.detail) {
          detail = String(body.detail);
        }
        throw new Error(detail);
      }

      const data = await res.json();
      renderVerdict(data);
    } catch (err) {
      showError(`Prediction failed: ${err.message || "Check that the FastAPI server is running."}`);
    } finally {
      setLoading(false);
    }
  });
})();
