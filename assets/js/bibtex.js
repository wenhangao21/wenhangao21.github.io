(async function () {
  const viewer = document.getElementById('bibtex-viewer');
  const citation = document.getElementById('bibtex-text');
  const controls = document.getElementById('bibtex-controls');
  const copy = document.getElementById('bibtex-copy');
  const status = document.getElementById('bibtex-status');
  const filename = new URLSearchParams(window.location.search).get('file');

  if (!filename || !/^[A-Za-z0-9_-]+\.bib$/.test(filename)) {
    status.textContent = 'Open a BibTeX link from the publications list to view its citation.';
    return;
  }

  let bibtex;
  status.textContent = 'Loading citation…';
  try {
    const response = await fetch(`${viewer.dataset.filesUrl}/${encodeURIComponent(filename)}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    bibtex = await response.text();
  } catch (error) {
    status.textContent = 'Could not load the citation. Please go back and try the BibTeX link again.';
    return;
  }

  citation.textContent = bibtex;
  citation.hidden = false;
  controls.hidden = false;
  status.textContent = '';

  copy.addEventListener('click', async function () {
    if (navigator.clipboard) {
      try {
        await navigator.clipboard.writeText(bibtex);
        status.textContent = 'Copied to clipboard.';
        return;
      } catch (error) {
        // Select the citation for manual copying if clipboard access is blocked.
      }
    }

    const selection = window.getSelection();
    if (selection) {
      const range = document.createRange();
      range.selectNodeContents(citation);
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'Citation selected. Press Ctrl+C or Command+C to copy.';
    } else {
      status.textContent = 'Clipboard access is unavailable. Select and copy the citation manually.';
    }
  });
})();
