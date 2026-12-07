'use strict';
const API =
  window.STROKE_API_URL ||
  (location.pathname.startsWith('/web/')
    ? location.origin
    : `${location.protocol}//${location.hostname || '127.0.0.1'}:8000`);
const $ = (id) => document.getElementById(id),
  app = $('app');
const esc = (value) =>
  String(value ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  );
const disclaimer =
  'Hệ thống chỉ mang tính chất tham khảo và hỗ trợ sàng lọc, không thay thế hoàn toàn chỉ định chẩn đoán chính thức từ Bác sĩ chuyên khoa.';
let me = null,
  currentPatients = [],
  currentHistory = [];
function status(message, type = 'error') {
  if ($('status')) {
    $('status').className = 'notice ' + type;
    $('status').textContent = message;
  }
}
async function request(path, { method = 'GET', body, raw = false } = {}) {
  const headers = {};
  if (localStorage.getItem('token'))
    headers.Authorization = 'Bearer ' + localStorage.getItem('token');
  if (body && !(body instanceof FormData)) headers['Content-Type'] = 'application/json';
  const response = await fetch(API + path, {
    method,
    headers,
    body: body instanceof FormData ? body : body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    let d;
    try {
      d = await response.json();
    } catch {
      d = { detail: 'Không thể xử lý yêu cầu' };
    }
    if (response.status === 401 && document.body.dataset.page !== 'auth') {
      localStorage.removeItem('token');
      location.href = 'DANGKY DANGNHAP.HTML';
    }
    throw Error(
      Array.isArray(d.detail)
        ? d.detail.map((x) => x.loc.join('.') + ': ' + x.msg).join('; ')
        : d.detail || 'Lỗi kết nối',
    );
  }
  return raw ? response.blob() : response.json();
}
function handle(fn) {
  return async (event) => {
    try {
      await fn(event);
    } catch (e) {
      status(e.message);
    }
  };
}
function empty(text = 'Chưa có dữ liệu.') {
  return `<div class="empty"><div class="symbol">＋</div>${esc(text)}</div>`;
}
function table(heads, rows) {
  return rows.length
    ? `<div class="table-wrap"><table><thead><tr>${heads.map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
    : empty();
}
function badge(h) {
  let high = h.prediction_result === 1;
  return `<span class="pill ${high ? 'badge-high' : 'badge-low'}">${high ? 'Cần kiểm tra thêm' : 'Dưới ngưỡng'}</span>`;
}
async function download(path, name) {
  const blob = await request(path, { raw: true });
  const a = document.createElement('a'),
    url = URL.createObjectURL(blob);
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
function field(id, label, options = {}, value = '') {
  let { type = 'text', min, max, step, choices, required = true, hint = '' } = options;
  return `<div class="field"><label for="${id}">${label}${required ? ' *' : ''}</label>${choices ? `<select id="${id}" name="${id}" ${required ? 'required' : ''}><option value="">Chọn thông tin</option>${choices.map(([v, t]) => `<option value="${esc(v)}" ${value === v ? 'selected' : ''}>${esc(t)}</option>`).join('')}</select>` : `<input id="${id}" name="${id}" type="${type}" value="${esc(value)}" ${required ? 'required' : ''} ${min !== undefined ? `min="${min}"` : ''} ${max !== undefined ? `max="${max}"` : ''} ${step ? `step="${step}"` : ''}>`}${hint ? `<div class="hint">${hint}</div>` : ''}</div>`;
}
function shell(title, description, content) {
  let role = { user: 'Người dùng', doctor: 'Bác sĩ', admin: 'Quản trị viên' }[me.role];
  app.innerHTML = `<div class="layout"><aside class="sidebar"><div class="brand"><span class="mark">＋</span>StrokeCare</div><div class="subtitle">EARLY RISK SCREENING</div><nav><a href="TRANG KTRA.HTML" class="${document.body.dataset.page === 'screen' ? 'active' : ''}">◈ &nbsp; Sàng lọc sức khỏe</a><a href="LICH_SU.HTML" class="${document.body.dataset.page === 'history' ? 'active' : ''}">◷ &nbsp; Lịch sử của tôi</a>${me.role !== 'user' ? `<a href="QUAN_LY.HTML" class="${document.body.dataset.page === 'manage' ? 'active' : ''}">▦ &nbsp; ${me.role === 'doctor' ? 'Hồ sơ bệnh nhân' : 'Quản trị hệ thống'}</a>` : ''}</nav><div class="profile"><strong>${esc(me.full_name)}</strong><small>${role}</small><button id="logout">Đăng xuất</button></div></aside><main class="main"><div class="topbar"><span>Không gian chăm sóc sức khỏe / ${role}</span><span class="pill">● Hệ thống đang hoạt động</span></div><header class="pagehead"><div><div class="eyebrow">STROKECARE / ${role}</div><h1>${title}</h1><p class="muted">${description}</p></div><button class="secondary small" id="mobileLogout">Đăng xuất</button></header><div id="status" role="status" aria-live="polite"></div>${content}<footer class="footnote">${disclaimer}<br>Điểm dự đoán phản ánh mô hình trên dữ liệu nghiên cứu, chưa phải xác suất mắc bệnh đã được kiểm chứng lâm sàng.</footer></main></div>`;
  const logout = () => {
    localStorage.removeItem('token');
    location.href = 'DANGKY DANGNHAP.HTML';
  };
  $('logout').onclick = logout;
  $('mobileLogout').onclick = logout;
}
async function auth() {
  let config = await request('/config');
  app.innerHTML = `<div class="auth"><section class="auth-art"><div><div class="brand"><span class="mark">＋</span>StrokeCare</div><div class="eyebrow" style="margin-top:8px">EARLY STROKE RISK SCREENING</div></div><div class="hero"><div class="eyebrow">HIỂU SỨC KHỎE CỦA BẠN</div><h1>Một bước chủ động.<br>Một tương lai<br><span style="color:#63d1bd">khỏe mạnh hơn.</span></h1><p>Kết nối dữ liệu sức khỏe với mô hình học máy để nhận diện sớm yếu tố nguy cơ và theo dõi thay đổi theo thời gian.</p><div class="art-chart" aria-hidden="true">${[35, 55, 48, 72, 60, 85, 68, 92].map((h) => `<i style="height:${h}%"></i>`).join('')}</div></div><footer class="hint">Dự án nghiên cứu sinh viên · AI minh bạch với SHAP<br>${disclaimer}</footer></section><section class="auth-form"><div class="auth-box"><div class="eyebrow">CHÀO MỪNG ĐẾN STROKECARE</div><h1 style="margin-top:10px">Chăm sóc từ sự thấu hiểu</h1><p class="muted">Đăng nhập để bắt đầu theo dõi sức khỏe.</p><div class="tabs"><button id="loginTab" class="active">Đăng nhập</button><button id="registerTab">Tạo tài khoản</button></div><div id="status" role="alert"></div><form id="loginForm">${field('loginEmail', 'Email', { type: 'email' })}${field('loginPassword', 'Mật khẩu', { type: 'password' })}<button style="width:100%" type="submit">Đăng nhập →</button></form><form id="registerForm" hidden>${field('fullName', 'Họ và tên')}${field('registerEmail', 'Email', { type: 'email' })}<div class="grid">${field('registerPassword', 'Mật khẩu', { type: 'password', hint: 'Tối thiểu 6 ký tự, tối đa 72 byte UTF-8' })}${field('confirmPassword', 'Nhập lại mật khẩu', { type: 'password' })}</div>${field(
    'registerRole',
    'Bạn sử dụng với vai trò',
    {
      choices: config.demo_mode
        ? [
            ['user', 'Người dùng cá nhân'],
            ['doctor', 'Bác sĩ / Cán bộ y tế'],
          ]
        : [['user', 'Người dùng cá nhân']],
    },
    'user',
  )}${field('region', 'Tỉnh / Thành phố', { required: false })}<button style="width:100%" type="submit">Tạo tài khoản →</button>${config.demo_mode ? '<p class="hint">Chế độ trình diễn: có thể tự tạo tài khoản bác sĩ. Khi triển khai, quyền bác sĩ do Admin cấp.</p>' : ''}</form>${config.demo_mode ? '<div style="margin-top:30px"><p class="hint">TRẢI NGHIỆM NHANH · DỮ LIỆU DEMO</p><div class="demo-grid"><button data-demo="user">◉ Người dùng</button><button data-demo="doctor">✚ Bác sĩ</button><button data-demo="admin">▦ Admin</button></div><p class="hint">Các tài khoản mẫu dùng chung, chỉ nhập dữ liệu giả để demo.</p></div>' : ''}</div></section></div>`;
  function mode(register) {
    $('loginForm').hidden = register;
    $('registerForm').hidden = !register;
    $('loginTab').classList.toggle('active', !register);
    $('registerTab').classList.toggle('active', register);
    status('', '');
  }
  $('loginTab').onclick = () => mode(false);
  $('registerTab').onclick = () => mode(true);
  function enter(data) {
    localStorage.setItem('token', data.access_token);
    location.href = data.role === 'user' ? 'TRANG KTRA.HTML' : 'QUAN_LY.HTML';
  }
  $('loginForm').onsubmit = handle(async (e) => {
    e.preventDefault();
    enter(
      await request('/auth/login', {
        method: 'POST',
        body: { email: $('loginEmail').value, password: $('loginPassword').value },
      }),
    );
  });
  $('registerForm').onsubmit = handle(async (e) => {
    e.preventDefault();
    if ($('registerPassword').value !== $('confirmPassword').value)
      throw Error('Mật khẩu nhập lại không khớp');
    await request('/auth/register', {
      method: 'POST',
      body: {
        full_name: $('fullName').value,
        email: $('registerEmail').value,
        password: $('registerPassword').value,
        role: $('registerRole').value,
        region: $('region').value,
      },
    });
    $('loginEmail').value = $('registerEmail').value;
    mode(false);
    status('Tạo tài khoản thành công. Bạn có thể đăng nhập ngay.', 'success');
  });
  document.querySelectorAll('[data-demo]').forEach(
    (b) =>
      (b.onclick = handle(async () => {
        b.disabled = true;
        try {
          enter(await request('/auth/demo/' + b.dataset.demo, { method: 'POST' }));
        } finally {
          b.disabled = false;
        }
      })),
  );
}
const featureFields = () =>
  field('age', 'Độ tuổi', { type: 'number', min: 0, max: 120, step: '0.1' }) +
  field('gender', 'Giới tính', {
    choices: [
      ['Male', 'Nam'],
      ['Female', 'Nữ'],
      ['Other', 'Khác'],
    ],
  }) +
  field('avg_glucose_level', 'Đường huyết trung bình', {
    type: 'number',
    min: 1,
    max: 1000,
    step: '0.1',
    hint: 'Đơn vị mg/dL · sử dụng kết quả xét nghiệm',
  }) +
  field('bmi', 'Chỉ số BMI', {
    type: 'number',
    min: 10,
    max: 100,
    step: '0.1',
    hint: 'BMI = cân nặng (kg) / chiều cao² (m)',
  }) +
  field('hypertension', 'Tiền sử tăng huyết áp', {
    choices: [
      ['0', 'Không'],
      ['1', 'Có'],
    ],
  }) +
  field('heart_disease', 'Tiền sử bệnh tim', {
    choices: [
      ['0', 'Không'],
      ['1', 'Có'],
    ],
  }) +
  field('ever_married', 'Tình trạng hôn nhân', {
    choices: [
      ['Yes', 'Đã kết hôn'],
      ['No', 'Chưa kết hôn'],
    ],
  }) +
  field('work_type', 'Loại công việc', {
    choices: [
      ['Private', 'Tư nhân'],
      ['Self-employed', 'Tự kinh doanh'],
      ['Govt_job', 'Nhà nước'],
      ['children', 'Trẻ em'],
      ['Never_worked', 'Chưa từng làm việc'],
    ],
  }) +
  field('Residence_type', 'Nơi cư trú', {
    choices: [
      ['Urban', 'Thành thị'],
      ['Rural', 'Nông thôn'],
    ],
  }) +
  field('smoking_status', 'Tình trạng hút thuốc', {
    choices: [
      ['never smoked', 'Chưa từng hút'],
      ['formerly smoked', 'Đã bỏ thuốc'],
      ['smokes', 'Đang hút'],
      ['Unknown', 'Không rõ'],
    ],
  });
async function screen() {
  shell(
    'Sàng lọc nguy cơ đột quỵ',
    'Điền 10 thông tin sức khỏe để nhận kết quả và giải thích từ mô hình AI.',
    `<div class="columns"><section class="card"><h2>Thông tin sức khỏe</h2><form id="screenForm">${me.role === 'doctor' ? '<div class="grid">' + field('patient', 'Hồ sơ bệnh nhân', { choices: [], hint: 'Chọn bệnh nhân để lưu kết quả vào hồ sơ; tạo hồ sơ tại mục Quản lý.' }) + field('cutoff', 'Ngưỡng cảnh báo (tùy chọn)', { type: 'number', min: 0.001, max: 0.999, step: 0.001, required: false, hint: 'Để trống: sử dụng ngưỡng đã chọn từ dữ liệu huấn luyện.' }) + '</div>' : ''}<div class="grid">${featureFields()}</div><div class="toolbar"><button id="submitBtn" type="submit">Phân tích nguy cơ →</button><button type="button" id="sample" class="secondary">Điền dữ liệu mẫu</button></div></form></section><div><section class="card" id="result">${empty('Kết quả phân tích sẽ xuất hiện tại đây sau khi bạn gửi thông tin.')}</section><section class="notice"><strong>Hiểu kết quả của bạn</strong><br>Màu đỏ: điểm vượt ngưỡng cảnh báo. Màu vàng: điểm từ nửa ngưỡng đến dưới ngưỡng. Màu xanh: điểm thấp hơn. Các mức này là quy ước giao diện, không phải phân loại lâm sàng.</section></div></div>`,
  );
  if (me.role === 'doctor') {
    let patients = await request('/doctor/patients');
    $('patient').innerHTML =
      '<option value="">Chọn hồ sơ</option>' +
      patients
        .map((p) => `<option value="${p.id}">${esc(p.full_name)} (#${p.id})</option>`)
        .join('');
    const selected = new URLSearchParams(location.search).get('patient_id');
    if (selected) $('patient').value = selected;
  }
  $('sample').onclick = () => {
    let values = {
      age: 65,
      gender: 'Male',
      avg_glucose_level: 200,
      bmi: 28.1,
      hypertension: '1',
      heart_disease: '0',
      ever_married: 'Yes',
      work_type: 'Private',
      Residence_type: 'Urban',
      smoking_status: 'formerly smoked',
    };
    Object.entries(values).forEach(([k, v]) => ($(k).value = v));
  };
  $('screenForm').onsubmit = handle(async (e) => {
    e.preventDefault();
    const body = {};
    [
      'age',
      'gender',
      'hypertension',
      'heart_disease',
      'ever_married',
      'work_type',
      'Residence_type',
      'avg_glucose_level',
      'bmi',
      'smoking_status',
    ].forEach(
      (k) =>
        (body[k] = ['age', 'hypertension', 'heart_disease', 'avg_glucose_level', 'bmi'].includes(k)
          ? Number($(k).value)
          : $(k).value),
    );
    let query = new URLSearchParams();
    if (me.role === 'doctor') {
      query.set('patient_id', $('patient').value);
      if ($('cutoff').value) query.set('cutoff', $('cutoff').value);
    }
    $('submitBtn').disabled = true;
    $('submitBtn').textContent = 'Đang phân tích…';
    try {
      let d = await request('/predict?' + query, { method: 'POST', body });
      renderResult(d);
      status('Đã phân tích và lưu lịch sử thành công.', 'success');
    } finally {
      $('submitBtn').disabled = false;
      $('submitBtn').textContent = 'Phân tích nguy cơ →';
    }
  });
}
function renderResult(d) {
  const p = d.risk_probability * 100,
    high = d.prediction_result === 1,
    medium = !high && d.risk_probability >= d.threshold / 2;
  const color = high ? '#c35a45' : medium ? '#cc9c37' : '#168873';
  const max = Math.max(...d.shap.map((x) => Math.abs(x.value)), 0.001);
  const recs = Array.isArray(d.recommendations) && d.recommendations.length
    ? d.recommendations
    : [high ? 'Nên trao đổi với bác sĩ để được đánh giá thêm.' : 'Tiếp tục theo dõi chỉ số và kiểm tra sức khỏe định kỳ.'];
  $('result').innerHTML =
    `<div class="eyebrow">KẾT QUẢ PHÂN TÍCH</div><h2 style="margin-top:10px">Điểm nguy cơ từ mô hình</h2><div class="risk-number" style="color:${color}">${p.toFixed(1)}<span style="font-size:28px">%</span></div><span class="pill ${high ? 'badge-high' : medium ? 'badge-medium' : 'badge-low'}">${high ? 'Cần kiểm tra thêm' : medium ? 'Theo dõi sức khỏe' : 'Dưới ngưỡng cảnh báo'}</span><div class="risk-track"><div style="width:${p}%;background:${color}"></div></div><p class="muted">Ngưỡng phân loại áp dụng: ${(d.threshold * 100).toFixed(1)}%.</p><h3>Khuyến cáo cá nhân hóa</h3><ul style="margin:6px 0 14px 18px;padding:0;line-height:1.5">${recs.map((r) => `<li>${esc(r)}</li>`).join('')}</ul><h3>Các yếu tố tác động (SHAP)</h3>${d.shap
      .slice(0, 8)
      .map(
        (s) =>
          `<div class="shap-item"><header><span>${esc(s.feature)}</span><span>${s.value > 0 ? '+' : ''}${s.value.toFixed(3)}</span></header><div class="shap-track"><div style="width:${(Math.abs(s.value) / max) * 100}%;background:${s.value < 0 ? '#168873' : '#d97761'}"></div></div></div>`,
      )
      .join(
        '',
      )}<p class="hint">Đỏ: tăng điểm · Xanh: giảm điểm. Giá trị SHAP theo thang đầu ra thô của mô hình, không phải phần trăm nguy cơ hoặc quan hệ nhân quả.</p><button class="secondary small" onclick="window.print()">In kết quả / Lưu PDF</button>`;
}
function historyTable(rows, admin = false) {
  return table(
    admin
      ? ['Mã', 'Bệnh nhân', 'Ngày đo', 'Đường huyết', 'BMI', 'Điểm mô hình', 'Kết quả', 'Thao tác']
      : ['Ngày đo', 'Đường huyết', 'BMI', 'Điểm mô hình', 'Ngưỡng', 'Kết quả', 'Chi tiết'],
    rows.map((r, idx) =>
      admin
        ? [
            esc(r.id),
            esc(r.patient_name),
            esc(r.date),
            esc(r.glucose),
            esc(r.bmi),
            Number(r.risk).toFixed(1) + '%',
            badge(r),
            `<button class="small secondary" data-detail-idx="${idx}">Chi tiết</button> <button class="small danger" data-delete-history="${r.id}">Xóa</button>`,
          ]
        : [
            esc(r.date),
            esc(r.glucose) + ' mg/dL',
            esc(r.bmi),
            Number(r.risk).toFixed(1) + '%',
            ((r.threshold || 0.18) * 100).toFixed(1) + '%',
            badge(r),
            `<button class="small secondary" data-detail-idx="${idx}">Chi tiết</button>`,
          ],
    ),
  );
}
function bindHistoryDetails(container, rows, targetId) {
  const LABELS = {
    age: 'Tuổi',
    gender: 'Giới tính',
    avg_glucose_level: 'Đường huyết (mg/dL)',
    bmi: 'Chỉ số BMI',
    hypertension: 'Tăng huyết áp',
    heart_disease: 'Bệnh tim',
    ever_married: 'Kết hôn',
    work_type: 'Công việc',
    Residence_type: 'Nơi cư trú',
    smoking_status: 'Hút thuốc',
  };
  const VAL_MAP = {
    Male: 'Nam', Female: 'Nữ', Other: 'Khác',
    Yes: 'Có', No: 'Không', Urban: 'Thành thị', Rural: 'Nông thôn',
    Private: 'Tư nhân', 'Self-employed': 'Tự kinh doanh', Govt_job: 'Nhà nước',
    children: 'Trẻ em', Never_worked: 'Chưa từng làm việc',
    'never smoked': 'Chưa từng hút', 'formerly smoked': 'Đã bỏ thuốc', smokes: 'Đang hút', Unknown: 'Không rõ',
  };
  container.querySelectorAll('[data-detail-idx]').forEach((btn) => {
    btn.onclick = () => {
      const r = rows[Number(btn.dataset.detailIdx)];
      const panel = $(targetId);
      if (!r || !panel) return;
      const inp = r.input || {};
      const items = Object.entries(LABELS).map(([k, lbl]) => {
        let v = inp[k];
        if (k === 'hypertension' || k === 'heart_disease') v = Number(v) === 1 ? 'Có' : 'Không';
        else if (v !== undefined && v !== null) v = VAL_MAP[v] || v;
        else v = '—';
        return `<div><span class="muted">${lbl}:</span> <strong>${esc(v)}</strong></div>`;
      }).join('');
      const shap = Array.isArray(r.shap) ? r.shap : [];
      const maxS = Math.max(...shap.map((x) => Math.abs(x.value)), 0.001);
      const recs = Array.isArray(r.recommendations) ? r.recommendations : [];
      panel.hidden = false;
      panel.innerHTML = `<div class="toolbar"><h3 style="margin:0;flex:1">Chi tiết lần đo · ${esc(r.date)}</h3><button class="small secondary" id="${targetId}_close">Đóng</button></div><div class="grid" style="margin:10px 0">${items}</div>${shap.length ? '<h4>Yếu tố tác động (SHAP)</h4>' + shap.slice(0, 8).map((s) => `<div class="shap-item"><header><span>${esc(s.feature)}</span><span>${s.value > 0 ? '+' : ''}${s.value.toFixed(3)}</span></header><div class="shap-track"><div style="width:${(Math.abs(s.value) / maxS) * 100}%;background:${s.value < 0 ? '#168873' : '#d97761'}"></div></div></div>`).join('') : ''}${recs.length ? '<h4>Khuyến cáo</h4><ul style="margin:6px 0 0 18px">' + recs.map((x) => `<li>${esc(x)}</li>`).join('') + '</ul>' : ''}`;
      $(`${targetId}_close`).onclick = () => { panel.hidden = true; };
      panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    };
  });
}
function drawChart(id, rows) {
  const c = $(id);
  if (!c) return;
  let x = c.getContext('2d');
  c.width = Math.max(320, c.clientWidth * 2);
  c.height = 440;
  const w = c.width,
    h = c.height;
  x.clearRect(0, 0, w, h);
  x.font = '22px Segoe UI';
  for (let i = 0; i <= 4; i++) {
    let y = 30 + i * 85;
    x.strokeStyle = '#e3ebef';
    x.beginPath();
    x.moveTo(60, y);
    x.lineTo(w - 20, y);
    x.stroke();
    x.fillStyle = '#78909c';
    x.fillText(100 - i * 25 + '%', 0, y + 8);
  }
  if (!rows.length) return;
  let coords = rows.map((r, i) => [
    70 + (i * (w - 110)) / Math.max(1, rows.length - 1),
    370 - r.risk * 3.4,
  ]);
  x.strokeStyle = '#087f8c';
  x.lineWidth = 4;
  x.beginPath();
  coords.forEach(([px, py], i) => (i ? x.lineTo(px, py) : x.moveTo(px, py)));
  x.stroke();
  coords.forEach(([px, py]) => {
    x.beginPath();
    x.arc(px, py, 6, 0, Math.PI * 2);
    x.fillStyle = '#087f8c';
    x.fill();
  });
  x.fillStyle = '#78909c';
  x.fillText(rows[0].date, 60, 420);
  if (rows.length > 1) x.fillText(rows.at(-1).date, Math.max(60, w - 300), 420);
}
async function history() {
  let rows = await request('/history');
  const rev = [...rows].reverse();
  shell(
    'Lịch sử sức khỏe',
    'Nhìn lại các lần sàng lọc để hiểu sự thay đổi của bạn.',
    `<div class="stats"><div class="stat"><span>Tổng lần sàng lọc</span><strong>${rows.length}</strong></div><div class="stat"><span>Điểm lần gần nhất</span><strong>${rows.length ? rows.at(-1).risk.toFixed(1) + '%' : '—'}</strong></div><div class="stat"><span>Lần vượt ngưỡng</span><strong>${rows.filter((r) => r.prediction_result === 1).length}</strong></div><div class="stat"><span>Trạng thái theo dõi</span><strong style="font-size:20px">${rows.length ? 'Đã có dữ liệu' : 'Chưa sàng lọc'}</strong></div></div><section class="card"><h2>Diễn biến điểm nguy cơ</h2>${rows.length ? '<canvas id="trend" class="chart" aria-label="Diễn biến điểm nguy cơ"></canvas>' : empty('Chưa có dữ liệu lịch sử sàng lọc.')}</section><section class="card"><h2>Các lần đo gần đây</h2><div id="historyList">${historyTable(rev)}</div></section><section class="card" id="historyDetail" hidden></section>`,
  );
  drawChart('trend', rows);
  bindHistoryDetails($('historyList'), rev, 'historyDetail');
}
async function doctor() {
  shell(
    'Quản lý bệnh nhân',
    'Theo dõi hồ sơ, sàng lọc theo ca và xử lý danh sách bệnh nhân.',
    `<div class="stats" id="doctorStats"></div><section class="card"><div class="toolbar"><h2 style="margin:0;flex:1">Hồ sơ bệnh nhân</h2><select id="exportFormat"><option value="xlsx">Excel (kèm biểu đồ)</option><option value="pdf">PDF (kèm biểu đồ)</option></select><button id="export" class="secondary">Xuất báo cáo</button></div><div class="toolbar"><input id="query" placeholder="Tìm theo họ tên hoặc email…" aria-label="Tìm bệnh nhân"><button id="search">Tìm kiếm</button></div><div id="patients"></div><details><summary>＋ Tạo hồ sơ bệnh nhân mới</summary><form id="patientForm"><div class="grid">${field('patientName', 'Họ và tên')}${field('patientRegion', 'Tỉnh / Thành phố', { required: false })}</div><button>Tạo hồ sơ</button></form><p class="hint">Hồ sơ tạo bởi bác sĩ không cần mật khẩu hay tài khoản đăng nhập cho bệnh nhân.</p></details></section><section class="card" id="patientDetails" hidden><div class="toolbar"><h2 id="patientTitle" style="margin:0;flex:1">Lịch sử bệnh nhân</h2><button class="small secondary" id="exportPatientXlsx">Xuất Excel hồ sơ</button><button class="small secondary" id="exportPatientPdf">Xuất PDF hồ sơ</button></div><canvas id="trend" class="chart"></canvas><div id="patientHistory"></div></section><section class="card" id="patientRecordDetail" hidden></section><section class="card"><h2>Sàng lọc hàng loạt</h2><p class="muted">Nhập tệp CSV UTF-8 hoặc Excel XLSX, tối đa 100 bệnh nhân / 2 MB. Có thể thêm patient_id để lưu vào hồ sơ có sẵn; nếu bỏ trống, hệ thống tạo hồ sơ mới.</p><form id="batchForm"><div class="grid">${field('batchFile', 'Danh sách bệnh nhân', { type: 'file' })}${field('batchCutoff', 'Ngưỡng cảnh báo (0–1)', { type: 'number', min: 0.001, max: 0.999, step: 0.001, required: false, hint: 'Để trống để dùng ngưỡng của mô hình.' })}</div><div class="toolbar"><button id="batchSubmit">Phân tích danh sách</button><button type="button" id="template" class="secondary">Tải CSV mẫu</button><label style="margin:0"><input id="highOnly" type="checkbox" style="width:auto"> Chỉ xem ca vượt ngưỡng</label></div></form><div id="batchResults"></div></section>`,
  );
  let batchRows = [];
  let activePatientId = null;
  async function patients() {
    currentPatients = await request('/doctor/patients?q=' + encodeURIComponent($('query').value));
    $('doctorStats').innerHTML = [
      ['Hồ sơ đang hiển thị', currentPatients.length],
      ['Định dạng nhập', 'CSV / XLSX'],
      ['Giải thích', 'SHAP'],
      ['Xuất báo cáo', 'Excel / PDF'],
    ]
      .map(
        ([l, v]) =>
          `<div class="stat"><span>${l}</span><strong style="font-size:23px">${v}</strong></div>`,
      )
      .join('');
    $('patients').innerHTML = table(
      ['Mã', 'Họ và tên', 'Email hồ sơ', 'Khu vực', 'Thao tác'],
      currentPatients.map((p) => [
        p.id,
        esc(p.full_name),
        esc(p.email),
        esc(p.region || 'Chưa cập nhật'),
        `<button class="small secondary" data-patient="${p.id}">Xem hồ sơ</button><a href="TRANG KTRA.HTML?patient_id=${p.id}">Sàng lọc →</a>`,
      ]),
    );
    document.querySelectorAll('[data-patient]').forEach(
      (b) =>
        (b.onclick = handle(async () => {
          activePatientId = Number(b.dataset.patient);
          let rows = await request('/doctor/patient/' + activePatientId + '/history');
          const rev = [...rows].reverse();
          $('patientDetails').hidden = false;
          $('patientRecordDetail').hidden = true;
          $('patientTitle').textContent =
            'Hồ sơ · ' + currentPatients.find((p) => p.id === activePatientId).full_name;
          $('patientHistory').innerHTML = historyTable(rev);
          bindHistoryDetails($('patientHistory'), rev, 'patientRecordDetail');
          drawChart('trend', rows);
          $('patientDetails').scrollIntoView({ behavior: 'smooth' });
        })),
    );
  }
  $('exportPatientXlsx').onclick = handle(() => {
    if (activePatientId) download(`/doctor/export?format=xlsx&patient_id=${activePatientId}`, `screening_patient_${activePatientId}.xlsx`);
  });
  $('exportPatientPdf').onclick = handle(() => {
    if (activePatientId) download(`/doctor/export?format=pdf&patient_id=${activePatientId}`, `screening_patient_${activePatientId}.pdf`);
  });
  $('search').onclick = handle(patients);
  $('query').onkeydown = (e) => {
    if (e.key === 'Enter') handle(patients)(e);
  };
  $('patientForm').onsubmit = handle(async (e) => {
    e.preventDefault();
    await request('/doctor/patients', {
      method: 'POST',
      body: { full_name: $('patientName').value, region: $('patientRegion').value },
    });
    $('patientForm').reset();
    await patients();
    status('Đã tạo hồ sơ bệnh nhân.', 'success');
  });
  $('export').onclick = handle(() =>
    download(
      '/doctor/export?format=' + $('exportFormat').value,
      'screening.' + $('exportFormat').value,
    ),
  );
  $('template').onclick = handle(() => download('/doctor/template', 'screening_template.csv'));
  function renderBatch() {
    let rows = $('highOnly').checked
      ? batchRows.filter((r) => r.prediction_result === 1)
      : batchRows;
    $('batchResults').innerHTML = table(
      ['Dòng', 'Bệnh nhân', 'Điểm mô hình', 'Kết quả'],
      rows.map((r) => [
        r.row,
        esc(r.full_name || r.patient_id),
        r.status === 'ok' ? (r.risk_probability * 100).toFixed(1) + '%' : '—',
        r.status === 'ok' ? badge(r) : `<span class="badge-high">${esc(r.message)}</span>`,
      ]),
    );
  }
  $('highOnly').onchange = renderBatch;
  $('batchFile').accept = '.csv,.xlsx';
  $('batchForm').onsubmit = handle(async (e) => {
    e.preventDefault();
    let file = $('batchFile').files[0];
    if (file.size > 2 * 1024 * 1024) throw Error('Tệp tối đa 2 MB');
    let body = new FormData();
    body.append('file', file);
    let query = $('batchCutoff').value ? '?cutoff=' + $('batchCutoff').value : '';
    $('batchSubmit').disabled = true;
    try {
      let d = await request('/doctor/batch' + query, { method: 'POST', body });
      batchRows = d.results;
      renderBatch();
      status(
        `Hoàn tất ${d.success}/${d.total} dòng. Các dòng không hợp lệ được ghi rõ bên dưới.`,
        'success',
      );
      await patients();
    } finally {
      $('batchSubmit').disabled = false;
    }
  });
  await patients();
}
async function admin() {
  shell(
    'Tổng quan hệ thống',
    'Quản lý tài khoản, theo dõi sàng lọc và giám sát mô hình.',
    `<div id="stats" class="stats"></div><div class="columns"><section class="card"><h2>Ca vượt ngưỡng theo độ tuổi</h2><div id="ages"></div></section><section class="card"><h2>Ca vượt ngưỡng theo khu vực</h2><div id="regions"></div></section></div><section class="card"><h2>Quản lý tài khoản</h2><div id="users"></div></section><section class="card"><div class="toolbar"><h2 style="flex:1;margin:0">Mô hình đang phục vụ</h2><button id="reload" class="secondary">Nạp lại mô hình</button></div><div id="modelInfo"></div></section><section class="card"><h2>Nhật ký sàng lọc toàn hệ thống</h2><div id="allHistory"></div></section><section class="card" id="adminHistoryDetail" hidden></section><section class="card"><h2>Nhật ký hoạt động API (50 lượt gần nhất)</h2><div id="apiLogs"></div></section>`,
  );
  async function refresh() {
    let [stats, users, system, history, logs] = await Promise.all([
      request('/admin/stats'),
      request('/admin/users'),
      request('/admin/system'),
      request('/admin/history'),
      request('/admin/logs?limit=50'),
    ]);
    $('stats').innerHTML = [
      ['Tài khoản', stats.users],
      ['Bác sĩ', stats.doctors],
      ['Lượt sàng lọc', stats.predictions],
      ['Lượt vượt ngưỡng', stats.high_risk],
    ]
      .map(([l, v]) => `<div class="stat"><span>${l}</span><strong>${v}</strong></div>`)
      .join('');
    for (let [id, values] of [
      ['ages', stats.high_by_age],
      ['regions', stats.high_by_region],
    ]) {
      $(id).innerHTML =
        Object.entries(values)
          .map(
            ([k, v]) =>
              `<div class="shap-item"><header><span>${esc(k)}</span><strong>${v}</strong></header><div class="shap-track"><div style="width:${(v / Math.max(1, stats.high_risk)) * 100}%;background:#168873"></div></div></div>`,
          )
          .join('') || empty('Chưa có ca vượt ngưỡng.');
    }
    $('users').innerHTML = table(
      ['Mã', 'Họ tên', 'Email', 'Vai trò', 'Trạng thái', 'Thao tác'],
      users.map((u) => [
        u.id,
        esc(u.full_name),
        esc(u.email),
        `<select id="role-${u.id}" aria-label="Vai trò ${esc(u.email)}">${['user', 'doctor', 'admin'].map((r) => `<option ${r === u.role ? 'selected' : ''} value="${r}">${{ user: 'Người dùng', doctor: 'Bác sĩ', admin: 'Admin' }[r]}</option>`).join('')}</select>`,
        `<span class="pill ${u.is_active ? '' : 'badge-high'}">${u.is_active ? 'Hoạt động' : 'Đã khóa'}</span>`,
        `<button class="small secondary" data-role="${u.id}">Lưu</button><button class="small secondary" data-lock="${u.id}" data-active="${u.is_active}">${u.is_active ? 'Khóa' : 'Mở khóa'}</button><button class="small danger" data-delete="${u.id}">Xóa</button>`,
      ]),
    );
    $('modelInfo').innerHTML =
      `<div class="grid"><div><p class="muted">Thuật toán</p><h2>${esc(system.model)}</h2><p class="hint">${esc(system.model_file)} · Phiên bản: <strong>${esc(system.model_version || 'v1.0')}</strong> (${system.model_size_kb || '—'} KB)</p><p class="hint">Cập nhật: ${esc(system.model_updated_at || '—')} · SHA-256: <code>${esc(system.model_sha256 || '—')}</code></p>${system.metrics ? `<p class="hint">Tập kiểm tra phát triển: Recall ${(system.metrics.recall * 100).toFixed(1)}% · Precision ${(system.metrics.precision * 100).toFixed(1)}% · ROC-AUC ${system.metrics.roc_auc.toFixed(4)}</p>` : ''}</div><div><p class="muted">Ngưỡng sàng lọc</p><h2>${(system.threshold * 100).toFixed(2)}%</h2><span class="pill">Database: ${esc(system.database)}</span> <span class="pill">API Logs: ${system.api_log_count ?? 0}</span></div></div>`;
    $('allHistory').innerHTML = historyTable(history, true);
    bindHistoryDetails($('allHistory'), history, 'adminHistoryDetail');
    $('apiLogs').innerHTML = table(
      ['Thời gian', 'Phương thức', 'Đường dẫn', 'Trạng thái', 'Người dùng', 'Vai trò', 'Xử lý'],
      logs.map((l) => [
        esc(l.timestamp),
        `<strong>${esc(l.method)}</strong>`,
        `<code>${esc(l.path)}</code>`,
        `<span class="pill ${l.status_code >= 400 ? 'badge-high' : 'badge-low'}">${l.status_code}</span>`,
        esc(l.user_email),
        esc(l.role),
        `${l.duration_ms} ms`,
      ]),
    );
    document.querySelectorAll('[data-role]').forEach(
      (b) =>
        (b.onclick = handle(async () => {
          await request('/admin/users/' + b.dataset.role, {
            method: 'PUT',
            body: { role: $('role-' + b.dataset.role).value },
          });
          await refresh();
          status('Đã cập nhật vai trò.', 'success');
        })),
    );
    document.querySelectorAll('[data-lock]').forEach(
      (b) =>
        (b.onclick = handle(async () => {
          await request('/admin/users/' + b.dataset.lock, {
            method: 'PUT',
            body: { is_active: b.dataset.active !== 'true' },
          });
          await refresh();
        })),
    );
    document.querySelectorAll('[data-delete]').forEach(
      (b) =>
        (b.onclick = handle(async () => {
          if (confirm('Xóa vĩnh viễn tài khoản này và lịch sử liên quan?')) {
            await request('/admin/users/' + b.dataset.delete, { method: 'DELETE' });
            await refresh();
          }
        })),
    );
    document.querySelectorAll('[data-delete-history]').forEach(
      (b) =>
        (b.onclick = handle(async () => {
          if (confirm('Xóa bản ghi lịch sử này?')) {
            await request('/admin/history/' + b.dataset.deleteHistory, { method: 'DELETE' });
            await refresh();
          }
        })),
    );
  }
  $('reload').onclick = handle(async () => {
    await request('/admin/model/reload', { method: 'POST' });
    await refresh();
    status('Đã nạp lại mô hình thành công.', 'success');
  });
  await refresh();
}
(async () => {
  try {
    if (document.body.dataset.page === 'auth') return await auth();
    if (!localStorage.getItem('token')) {
      location.href = 'DANGKY DANGNHAP.HTML';
      return;
    }
    me = await request('/auth/me');
    if (document.body.dataset.page === 'screen') await screen();
    else if (document.body.dataset.page === 'history') await history();
    else if (me.role === 'doctor') await doctor();
    else if (me.role === 'admin') await admin();
    else location.href = 'TRANG KTRA.HTML';
  } catch (e) {
    if (!$('status'))
      app.innerHTML =
        '<main class="main"><h1>Không thể tải ứng dụng</h1><div id="status"></div><p>Kiểm tra Backend đã chạy bằng run.py và thử tải lại trang.</p></main>';
    status(e.message);
  }
})();
