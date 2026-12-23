(function () {
  function show(fig, i) {
    var data = JSON.parse(fig.querySelector('.chart-data').textContent);
    var pts = data.points;
    if (!pts.length) return;
    i = Math.max(0, Math.min(pts.length - 1, i));
    fig.dataset.idx = i;
    var p = pts[i],
      svg = fig.querySelector('svg'),
      tip = fig.querySelector('.tip');
    var scale = svg.getBoundingClientRect().width / data.w;
    var cross = svg.querySelector('.cross'),
      band = svg.querySelector('.band');
    if (cross) {
      cross.setAttribute('x1', p.x);
      cross.setAttribute('x2', p.x);
      cross.setAttribute('visibility', 'visible');
    }
    if (band && data.kind === 'row') {
      band.setAttribute('y', p.y - 18);
      band.setAttribute('height', 36);
      band.setAttribute('width', data.w);
      band.setAttribute('visibility', 'visible');
    } else if (band) {
      band.setAttribute('x', p.x - data.band / 2);
      band.setAttribute('width', data.band);
      band.setAttribute('visibility', 'visible');
    }
    var halo = svg.querySelector('.halo');
    if (halo) {
      halo.setAttribute('cx', p.x);
      halo.setAttribute('cy', p.y);
      halo.setAttribute('visibility', 'visible');
    }
    tip.textContent = '';
    var head = document.createElement('div');
    head.className = 'tip-head';
    head.textContent = p.label;
    tip.appendChild(head);
    p.rows.forEach(function (r) {
      var row = document.createElement('div');
      row.className = 'tip-row';
      if (r.slot) {
        var key = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        key.setAttribute('width', '14');
        key.setAttribute('height', '10');
        var ln = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        ln.setAttribute('x1', '1');
        ln.setAttribute('x2', '13');
        ln.setAttribute('y1', '5');
        ln.setAttribute('y2', '5');
        ln.setAttribute('stroke', 'var(--s' + r.slot + ')');
        ln.setAttribute('stroke-width', '2.5');
        if (r.dashed) ln.setAttribute('stroke-dasharray', '3 2');
        key.appendChild(ln);
        row.appendChild(key);
      }
      var v = document.createElement('strong');
      v.textContent = r.value;
      var n = document.createElement('span');
      n.textContent = r.name;
      row.appendChild(v);
      row.appendChild(n);
      tip.appendChild(row);
    });
    tip.style.display = 'block';
    var left = p.x * scale + 12,
      maxLeft = svg.getBoundingClientRect().width - tip.offsetWidth - 4;
    if (left > maxLeft) left = p.x * scale - tip.offsetWidth - 12;
    tip.style.left = Math.max(0, left) + 'px';
    tip.style.top =
      (data.kind === 'xy' || data.kind === 'row' ? Math.max(0, p.y * scale - tip.offsetHeight / 2) : data.top * scale) + 'px';
  }
  function hide(fig) {
    var svg = fig.querySelector('svg');
    fig.querySelector('.tip').style.display = 'none';
    svg.querySelectorAll('.cross, .band, .halo').forEach(function (e) {
      e.setAttribute('visibility', 'hidden');
    });
  }
  document.querySelectorAll('figure.chart').forEach(function (fig) {
    var svg = fig.querySelector('svg');
    if (!svg) return;
    var data = JSON.parse(fig.querySelector('.chart-data').textContent);
    svg.addEventListener('pointermove', function (e) {
      var rect = svg.getBoundingClientRect(),
        x = ((e.clientX - rect.left) * data.w) / rect.width,
        y = ((e.clientY - rect.top) * data.h) / rect.height;
      var best = 0,
        dist = Infinity;
      data.points.forEach(function (p, i) {
        var d = data.kind === 'xy' ? Math.hypot(p.x - x, p.y - y) : data.kind === 'row' ? Math.abs(p.y - y) : Math.abs(p.x - x);
        if (d < dist) {
          dist = d;
          best = i;
        }
      });
      show(fig, best);
    });
    svg.addEventListener('pointerleave', function () {
      hide(fig);
    });
    fig.addEventListener('focus', function () {
      show(fig, fig.dataset.idx ? +fig.dataset.idx : data.points.length - 1);
    });
    fig.addEventListener('blur', function () {
      hide(fig);
    });
    fig.addEventListener('keydown', function (e) {
      var i = fig.dataset.idx ? +fig.dataset.idx : data.points.length - 1;
      if (e.key === 'ArrowLeft') {
        show(fig, i - 1);
        e.preventDefault();
      } else if (e.key === 'ArrowRight') {
        show(fig, i + 1);
        e.preventDefault();
      } else if (e.key === 'Escape') {
        hide(fig);
      }
    });
  });
})();
