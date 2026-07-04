/**
 * CBIR Engine — Frontend Logic
 * Handles: drag-drop upload, file picker, search, results rendering,
 *          lightbox, "Find Similar", k-slider, index stats, toast.
 */

const API = '';   // same origin — FastAPI serves this file

// ── DOM refs ─────────────────────────────────────────────────────────────────
const uploadZone    = document.getElementById('uploadZone');
const uploadIdle    = document.getElementById('uploadIdle');
const uploadPreview = document.getElementById('uploadPreview');
const previewImg    = document.getElementById('previewImg');
const previewMeta   = document.getElementById('previewMeta');
const fileInput     = document.getElementById('fileInput');
const browseBtn     = document.getElementById('browseBtn');
const clearBtn      = document.getElementById('clearBtn');
const searchBtn     = document.getElementById('searchBtn');
const kSlider       = document.getElementById('kSlider');
const kValue        = document.getElementById('kValue');
const resultsSection= document.getElementById('resultsSection');
const resultsTitle  = document.getElementById('resultsTitle');
const resultsMeta   = document.getElementById('resultsMeta');
const resultsGrid   = document.getElementById('resultsGrid');
const skeletonGrid  = document.getElementById('skeletonGrid');
const noResults     = document.getElementById('noResults');
const statLabel     = document.getElementById('statLabel');
const lightbox      = document.getElementById('lightbox');
const lbClose       = document.getElementById('lbClose');
const lbBackdrop    = document.getElementById('lightboxBackdrop');
const lbImage       = document.getElementById('lbImage');
const lbScoreBar    = document.getElementById('lbScoreBar');
const lbScoreValue  = document.getElementById('lbScoreValue');
const lbMeta        = document.getElementById('lbMeta');
const findSimilarBtn= document.getElementById('findSimilarBtn');
const toast         = document.getElementById('toast');

// ── State ─────────────────────────────────────────────────────────────────────
let currentFile    = null;   // File object currently queued
let activeHit      = null;   // Currently previewed search hit
let toastTimer     = null;

// ── Index stats on load ───────────────────────────────────────────────────────
async function loadStats() {
  try {
    const res = await fetch(`${API}/api/index/stats`);
    if (!res.ok) throw new Error(res.statusText);
    const data = await res.json();
    statLabel.textContent =
      `${data.total_vectors.toLocaleString()} images · ${data.model}`;
  } catch {
    statLabel.textContent = 'Index offline';
    document.querySelector('.stat-dot').style.background = '#f43f5e';
    document.querySelector('.stat-dot').style.boxShadow = '0 0 6px #f43f5e';
  }
}
loadStats();

// ── k-slider ─────────────────────────────────────────────────────────────────
function updateSlider() {
  kValue.textContent = kSlider.value;
  const pct = ((kSlider.value - kSlider.min) / (kSlider.max - kSlider.min)) * 100;
  kSlider.style.setProperty('--val', `${pct}%`);
}
kSlider.addEventListener('input', updateSlider);
updateSlider();

// ── File handling ─────────────────────────────────────────────────────────────
browseBtn.addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
uploadZone.addEventListener('click', () => { if (!currentFile) fileInput.click(); });
uploadZone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') fileInput.click(); });

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

// Drag-and-drop
uploadZone.addEventListener('dragover', (e) => {
  e.preventDefault(); uploadZone.classList.add('drag-over');
});
['dragleave','dragend'].forEach(ev =>
  uploadZone.addEventListener(ev, () => uploadZone.classList.remove('drag-over'))
);
uploadZone.addEventListener('drop', (e) => {
  e.preventDefault(); uploadZone.classList.remove('drag-over');
  const f = e.dataTransfer?.files[0];
  if (f && f.type.startsWith('image/')) setFile(f);
  else showToast('Please drop a valid image file.', 'error');
});

function setFile(file) {
  currentFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImg.onload = () => {
    previewMeta.textContent =
      `${previewImg.naturalWidth}×${previewImg.naturalHeight} · ${(file.size/1024).toFixed(1)} KB`;
  };
  uploadIdle.classList.add('hidden');
  uploadPreview.classList.remove('hidden');
  searchBtn.disabled = false;

  // Auto-search
  doSearch();
}

clearBtn.addEventListener('click', (e) => {
  e.stopPropagation(); clearFile();
});

function clearFile() {
  currentFile = null;
  fileInput.value = '';
  previewImg.src = '';
  uploadIdle.classList.remove('hidden');
  uploadPreview.classList.add('hidden');
  searchBtn.disabled = true;
  resultsSection.classList.add('hidden');
}

// ── Search ────────────────────────────────────────────────────────────────────
searchBtn.addEventListener('click', doSearch);

async function doSearch() {
  if (!currentFile) return;

  const k = parseInt(kSlider.value, 10);
  const t0 = performance.now();

  // Show skeleton
  resultsSection.classList.remove('hidden');
  skeletonGrid.classList.remove('hidden');
  resultsGrid.classList.add('hidden');
  noResults.classList.add('hidden');
  resultsTitle.textContent = 'Searching…';
  resultsMeta.textContent  = '';
  searchBtn.classList.add('loading');
  searchBtn.disabled = true;

  const form = new FormData();
  form.append('file', currentFile);

  try {
    const res = await fetch(`${API}/api/search/by-image?k=${k}`, {
      method: 'POST', body: form,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || res.statusText);
    }
    const data = await res.json();
    const elapsed = ((performance.now() - t0) / 1000).toFixed(2);

    renderResults(data, elapsed);
  } catch (err) {
    showToast(`Search failed: ${err.message}`, 'error');
    skeletonGrid.classList.add('hidden');
    resultsTitle.textContent = 'Search failed';
  } finally {
    searchBtn.classList.remove('loading');
    searchBtn.disabled = false;
  }
}

// ── Render results ─────────────────────────────────────────────────────────────
function renderResults(data, elapsed) {
  skeletonGrid.classList.add('hidden');
  resultsGrid.innerHTML = '';

  if (!data.results || data.results.length === 0) {
    noResults.classList.remove('hidden');
    resultsTitle.textContent = 'No Results';
    return;
  }

  resultsTitle.textContent = `Results`;
  resultsMeta.textContent  =
    `${data.total_results} matches · ${elapsed}s`;

  data.results.forEach((hit, i) => {
    const card = buildCard(hit, i);
    resultsGrid.appendChild(card);
  });

  resultsGrid.classList.remove('hidden');
  noResults.classList.add('hidden');
}

function buildCard(hit, index) {
  const card = document.createElement('div');
  card.className = 'result-card';
  card.setAttribute('role', 'listitem');
  card.style.animationDelay = `${index * 0.04}s`;

  const imgUrl = hit.thumbnail_url || hit.image_url || '';
  const score  = (hit.score * 100).toFixed(1);

  card.innerHTML = `
    <div class="card-image-wrap">
      <img class="card-image"
           src="${imgUrl}"
           alt="${hit.metadata?.filename || 'Result image'}"
           loading="lazy"
           onerror="this.src='data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 1 1%22/>'"/>
    </div>
    <span class="score-badge">${score}%</span>
    <div class="card-footer">
      <span class="card-score">${score}%</span>
      <span class="card-filename">${hit.metadata?.filename || ''}</span>
    </div>
  `;

  card.addEventListener('click', () => openLightbox(hit));
  return card;
}

// ── Lightbox ──────────────────────────────────────────────────────────────────
function openLightbox(hit) {
  activeHit = hit;

  const imgUrl = hit.image_url || hit.thumbnail_url || '';
  lbImage.src = imgUrl;
  lbImage.alt = hit.metadata?.filename || 'Image';

  const score = hit.score;
  lbScoreBar.style.width = `${(score * 100).toFixed(1)}%`;
  lbScoreValue.textContent = `${(score * 100).toFixed(1)}%`;

  const m = hit.metadata || {};
  lbMeta.innerHTML = `
    <div class="lb-meta-row"><span class="lb-meta-key">Filename</span><span class="lb-meta-val">${m.filename || '—'}</span></div>
    <div class="lb-meta-row"><span class="lb-meta-key">Dimensions</span><span class="lb-meta-val">${m.width}×${m.height}</span></div>
    <div class="lb-meta-row"><span class="lb-meta-key">Format</span><span class="lb-meta-val">${m.format || '—'}</span></div>
    <div class="lb-meta-row"><span class="lb-meta-key">Size</span><span class="lb-meta-val">${(m.size_bytes / 1024).toFixed(1)} KB</span></div>
    <div class="lb-meta-row"><span class="lb-meta-key">Score</span><span class="lb-meta-val">${(score*100).toFixed(2)}%</span></div>
  `;

  lightbox.classList.remove('hidden');
  document.body.style.overflow = 'hidden';
  lbClose.focus();
}

function closeLightbox() {
  lightbox.classList.add('hidden');
  document.body.style.overflow = '';
  activeHit = null;
}

lbClose.addEventListener('click', closeLightbox);
lbBackdrop.addEventListener('click', closeLightbox);
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeLightbox(); });

// "Find Similar" — fetch image from result URL, set as new query
findSimilarBtn.addEventListener('click', async () => {
  if (!activeHit) return;

  closeLightbox();
  showToast('Fetching image for similarity search…');

  try {
    const imgUrl = activeHit.image_url || activeHit.thumbnail_url;
    const res = await fetch(imgUrl);
    if (!res.ok) throw new Error('Could not fetch image');
    const blob = await res.blob();
    const filename = activeHit.metadata?.filename || 'result.jpg';
    const file = new File([blob], filename, { type: blob.type });
    setFile(file);
  } catch (err) {
    showToast(`Could not load image: ${err.message}`, 'error');
  }
});

// ── Toast ─────────────────────────────────────────────────────────────────────
function showToast(msg, type = 'info', ms = 3000) {
  clearTimeout(toastTimer);
  toast.textContent = msg;
  toast.className = `toast ${type}`;
  toast.classList.remove('hidden');
  toastTimer = setTimeout(() => toast.classList.add('hidden'), ms);
}
