/**
 * static/js/main.js
 * Upload page logic: drag-drop, file validation, form submission.
 */

const uploadZone   = document.getElementById('upload-zone');
const fileInput    = document.getElementById('file-input');
const filePreview  = document.getElementById('file-preview');
const previewIcon  = document.getElementById('preview-icon');
const previewName  = document.getElementById('preview-name');
const previewSize  = document.getElementById('preview-size');
const previewRemov = document.getElementById('preview-remove');
const btnAnalyze   = document.getElementById('btn-analyze');
const errorEl      = document.getElementById('upload-error');

const IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.webp'];
const VIDEO_EXTS = ['.mp4', '.avi', '.mov'];
const MAX_IMAGE_MB = 10;
const MAX_VIDEO_MB = 50;

let selectedFile = null;

/* ── Drag and Drop ──────────────────────────────────────────────────── */
['dragenter', 'dragover'].forEach(evt => {
  uploadZone.addEventListener(evt, e => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
  });
});

['dragleave', 'drop'].forEach(evt => {
  uploadZone.addEventListener(evt, e => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
  });
});

uploadZone.addEventListener('drop', e => {
  const files = e.dataTransfer.files;
  if (files.length > 0) handleFile(files[0]);
});

uploadZone.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', () => {
  if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
});

previewRemov.addEventListener('click', e => {
  e.stopPropagation();
  clearFile();
});

/* ── File handling ──────────────────────────────────────────────────── */
function handleFile(file) {
  clearError();
  const ext = '.' + file.name.split('.').pop().toLowerCase();
  const isImage = IMAGE_EXTS.includes(ext);
  const isVideo = VIDEO_EXTS.includes(ext);

  if (!isImage && !isVideo) {
    showError('Unsupported file type. Please upload JPG, PNG, WEBP, MP4, AVI, or MOV.');
    return;
  }

  const sizeMB = file.size / (1024 * 1024);
  if (isImage && sizeMB > MAX_IMAGE_MB) {
    showError(`Image too large (${sizeMB.toFixed(1)} MB). Maximum is ${MAX_IMAGE_MB} MB.`);
    return;
  }
  if (isVideo && sizeMB > MAX_VIDEO_MB) {
    showError(`Video too large (${sizeMB.toFixed(1)} MB). Maximum is ${MAX_VIDEO_MB} MB.`);
    return;
  }

  selectedFile = file;

  // Show preview
  previewIcon.textContent = isVideo ? '🎬' : '🖼️';
  previewName.textContent = file.name;
  previewSize.textContent = `${sizeMB.toFixed(2)} MB — ${isVideo ? 'Video' : 'Image'}`;
  filePreview.style.display = 'flex';
  btnAnalyze.disabled = false;
}

function clearFile() {
  selectedFile = null;
  fileInput.value = '';
  filePreview.style.display = 'none';
  btnAnalyze.disabled = true;
  clearError();
}

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.style.display = 'block';
}

function clearError() {
  errorEl.textContent = '';
  errorEl.style.display = 'none';
}

/* ── Submit ─────────────────────────────────────────────────────────── */
btnAnalyze.addEventListener('click', async () => {
  if (!selectedFile) return;

  btnAnalyze.disabled = true;
  btnAnalyze.textContent = 'UPLOADING...';

  const ext = '.' + selectedFile.name.split('.').pop().toLowerCase();
  const isVideo = VIDEO_EXTS.includes(ext);
  const endpoint = isVideo ? '/analyze/video' : '/analyze/image';

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const res = await fetch(endpoint, { method: 'POST', body: formData });
    const data = await res.json();

    if (!res.ok) {
      showError(data.error || 'Upload failed. Please try again.');
      btnAnalyze.disabled = false;
      btnAnalyze.textContent = 'ANALYZE';
      return;
    }

    if (data.redirect) {
      window.location.href = data.redirect;
    }
  } catch (err) {
    showError('Network error. Is the server running?');
    btnAnalyze.disabled = false;
    btnAnalyze.textContent = 'ANALYZE';
  }
});
