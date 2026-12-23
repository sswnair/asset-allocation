(function () {
  var holder = document.getElementById('chooser-data');
  if (!holder) return;
  var D = JSON.parse(holder.textContent),
    byKey = {};
  D.rows.forEach(function (r) {
    byKey[r.key] = r;
  });
  var $ = function (id) {
    return document.getElementById(id);
  };
  var NS = 'http://www.w3.org/2000/svg';
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function svg(tag, attrs) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }
  function num(x, d, sign) {
    if (x === null || x === undefined || !isFinite(x)) return 'n/a';
    var v = Math.abs(+x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }),
      zero = !/[1-9]/.test(v);
    return (zero ? '' : x < 0 ? '-' : sign ? '+' : '') + v;
  }
  function pct(x, d, sign) {
    var t = num(x === null ? null : x * 100, d === undefined ? 1 : d, sign);
    return t === 'n/a' ? t : t + '%';
  }
  function usd(x, d) {
    return (x < 0 ? '-$' : '$') + num(Math.abs(x), d || 0);
  }
  var F = {
    pct: function (x) {
      return pct(x, 1);
    },
    pct0: function (x) {
      return pct(x, 0);
    },
    spct: function (x) {
      return pct(x, 1, true);
    },
    num: function (x) {
      return num(x, 2);
    },
    snum: function (x) {
      return num(x, 2, true);
    },
    money: function (x) {
      return x === null ? 'n/a' : '$' + num(x, 2);
    },
    int: function (x) {
      return num(x, 0);
    },
  };
  function stack(weights, label) {
    var s = el('span', 'stack'),
      fill = el('span', 'fill'),
      marks = el('span', 'marks'),
      said = [];
    s.setAttribute('role', 'img');
    marks.setAttribute('aria-hidden', 'true');
    weights.forEach(function (w, i) {
      if (w <= 0.0005) return;
      var a = el('i'),
        b = el('b', '', w >= 0.045 ? (w * 100).toFixed(0) : '');
      a.style.flex = b.style.flex = (w * 100).toFixed(2) + ' 0 0';
      a.style.background = 'var(--s' + (i + 1) + ')';
      a.title = D.classes[i] + ' ' + pct(w, 1);
      fill.appendChild(a);
      marks.appendChild(b);
      said.push(D.classes[i] + ' ' + pct(w, 0));
    });
    s.setAttribute('aria-label', (label ? label + ': ' : '') + said.join(', '));
    s.appendChild(fill);
    s.appendChild(marks);
    return s;
  }
  function said(weights) {
    var parts = [];
    weights.forEach(function (w, i) {
      if (Math.round(w * 100) > 0)
        parts.push(pct(w, 0) + ' ' + (/TIPS|REITs/.test(D.classes[i]) ? D.classes[i] : D.classes[i].toLowerCase()));
    });
    return parts.length > 1 ? parts.slice(0, -1).join(', ') + ' and ' + parts[parts.length - 1] : parts[0];
  }

  // -- the chance of reaching a goal: 8,000 paths of lognormal yearly returns, in mirrored pairs, the same draws for every mix --
  var draws = null;
  function normals(count) {
    var seed = 20261222,
      out = new Float64Array(count);
    function next() {
      seed = (seed + 0x6d2b79f5) | 0;
      var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    for (var i = 0; i < count; i += 2) {
      var r = Math.sqrt(-2 * Math.log(1 - next())),
        a = 2 * Math.PI * next();
      out[i] = r * Math.cos(a);
      if (i + 1 < count) out[i + 1] = r * Math.sin(a);
    }
    return out;
  }
  function chance(average, sigma, start, add, target, years) {
    var pairs = 4000;
    years = Math.max(1, Math.min(60, Math.round(years)));
    if (!draws || draws.length < pairs * years) draws = normals(pairs * years);
    var v = Math.log1p(Math.pow(sigma / (1 + average), 2)),
      m = Math.log1p(average) - v / 2,
      s = Math.sqrt(v),
      hits = 0;
    for (var p = 0; p < pairs; p++)
      for (var side = -1; side < 2; side += 2) {
        var w = start;
        for (var y = 0; y < years && w > 0; y++) w = w * Math.exp(m + side * s * draws[p * years + y]) + add;
        if (w >= target) hits++;
      }
    return hits / (2 * pairs);
  }
  window.allocationChance = chance;

  // -- ranking and filtering --
  var SHOWN = 8,
    STEADY = { Policy: true, 'Long-term': true }, // the kinds whose weights stay put, so a plan over years makes sense
    all = false,
    picked = null,
    list = $('rows'),
    items = {};
  Array.prototype.forEach.call(list.children, function (li) {
    items[li.dataset.key] = li;
  });
  function value(id) {
    var x = parseFloat($(id).value);
    return isFinite(x) ? x : null;
  }
  function score(r, by) {
    if (by === 'goal')
      return chance(r.average, r.m.sigma, value('start') || 0, value('add') || 0, value('target') || 0, value('years') || 1);
    if (by === 'utility') return r.average - 0.5 * (value('aversion') || 0) * r.m.sigma * r.m.sigma;
    return r.m[by];
  }
  function update(keep) {
    var by = $('rank').value,
      spec =
        by === 'goal'
          ? ['Chance of reaching the goal', 'pct0', true]
          : by === 'utility'
            ? ['Utility', 'pct', true]
            : D.measures[by];
    $('goal_fields').hidden = by !== 'goal';
    $('utility_fields').hidden = by !== 'utility';
    var pool = D.rows.filter(function (r) {
        return by !== 'goal' || STEADY[r.kind];
      }),
      sigma = value('max_sigma'),
      least = value('min_return'),
      fall = value('max_fall'),
      kinds = {};
    document.querySelectorAll('#controls input[type=checkbox]').forEach(function (c) {
      c.disabled = by === 'goal' && !STEADY[c.value];
      kinds[c.value] = c.checked;
    });
    var fits = pool
      .filter(function (r) {
        return (
          kinds[r.kind] &&
          (sigma === null || r.m.sigma <= sigma) &&
          (least === null || r.m.compound >= least) &&
          (fall === null || r.m.max_drawdown <= fall)
        );
      })
      .map(function (r) {
        return { r: r, s: score(r, by) };
      })
      .sort(function (a, b) {
        if (a.s === null || b.s === null) return a.s === b.s ? 0 : a.s === null ? 1 : -1;
        return spec[2] ? b.s - a.s : a.s - b.s;
      });
    $('first_head').textContent = spec[0];
    Object.keys(items).forEach(function (k) {
      items[k].hidden = true;
    });
    fits.forEach(function (x, i) {
      var li = items[x.r.key],
        n = li.querySelector('.first');
      n.textContent = F[spec[1]](x.s);
      n.dataset.label = spec[0];
      li.hidden = !(all || i < SHOWN);
      list.appendChild(li);
    });
    var v = $('verdict');
    v.hidden = false;
    v.textContent = '';
    if (!fits.length) {
      v.textContent = 'No approach meets these limits. Loosen one of them.';
      $('detail').hidden = true;
      $('more').hidden = true;
      return;
    }
    var best = fits[0].r,
      few = fits.length < pool.length,
      proper = /^(Sharpe|Sortino|Treynor|Jensen|M-|MAR|Calmar|Roy)/.test(spec[0]);
    v.appendChild(
      document.createTextNode(
        (few ? fits.length + ' of ' + pool.length + (fits.length === 1 ? ' meets' : ' meet') + ' these limits. ' : '') +
          'First by ' +
          (proper ? spec[0] : spec[0].charAt(0).toLowerCase() + spec[0].slice(1)) +
          ': ',
      ),
    );
    v.appendChild(el('strong', '', best.name));
    v.appendChild(
      document.createTextNode(
        ', at ' + F[spec[1]](fits[0].s) + '. On the prices of ' + D.today + ' it asks for ' + said(best.today) + '.',
      ),
    );
    var more = $('more');
    more.hidden = fits.length <= SHOWN;
    more.textContent = all ? 'Show the first ' + SHOWN : 'Show all ' + fits.length;
    var stays =
      keep &&
      picked &&
      fits.some(function (x) {
        return x.r.key === picked;
      });
    open(stays ? picked : best.key);
  }

  // -- one approach --
  function chart(title, sub, points, draw, read) {
    var W = 460,
      H = 210,
      L = 42,
      R = 10,
      T = 10,
      B = 24,
      fig = el('figure', 'chart small'),
      cap = el('figcaption');
    cap.appendChild(el('span', 'title', title));
    cap.appendChild(el('span', 'subtitle', sub));
    fig.appendChild(cap);
    var plot = el('div', 'plot'),
      s = svg('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': title }),
      tip = el('div', 'tip');
    var x = function (i) {
        return L + (i * (W - L - R)) / (points - 1);
      },
      y = draw(s, x, { top: T, bottom: H - B, left: L, right: W - R });
    D.months.forEach(function (m, i) {
      if (m.slice(0, 3) !== 'Dec' || +m.slice(4) % 3) return;
      var t = svg('text', { class: 'tick', x: x(i), y: H - 6, 'text-anchor': 'middle' });
      t.textContent = m.slice(4);
      s.appendChild(t);
    });
    var cross = svg('line', { class: 'cross', y1: T, y2: H - B, x1: 0, x2: 0, visibility: 'hidden' });
    s.appendChild(cross);
    function show(i) {
      i = Math.max(0, Math.min(points - 1, i));
      fig.dataset.i = i;
      cross.setAttribute('x1', x(i));
      cross.setAttribute('x2', x(i));
      cross.setAttribute('visibility', 'visible');
      tip.textContent = '';
      tip.appendChild(el('div', 'tip-head', D.months[i]));
      read(i).forEach(function (row) {
        var d = el('div', 'tip-row'),
          k = el('i', 'swatch');
        k.style.background = 'var(--s' + row[2] + ')';
        d.appendChild(k);
        d.appendChild(el('strong', '', row[1]));
        d.appendChild(el('span', '', row[0]));
        tip.appendChild(d);
      });
      tip.style.display = 'block';
      var scale = s.getBoundingClientRect().width / W,
        left = x(i) * scale + 10;
      if (left + tip.offsetWidth > s.getBoundingClientRect().width) left = x(i) * scale - tip.offsetWidth - 10;
      tip.style.left = Math.max(0, left) + 'px';
      tip.style.top = '4px';
    }
    function hide() {
      tip.style.display = 'none';
      cross.setAttribute('visibility', 'hidden');
    }
    s.addEventListener('pointermove', function (e) {
      var b = s.getBoundingClientRect();
      show(Math.round(((((e.clientX - b.left) * W) / b.width - L) / (W - L - R)) * (points - 1)));
    });
    s.addEventListener('pointerleave', hide);
    fig.tabIndex = 0;
    fig.setAttribute('aria-label', title + '. Use the arrow keys to read values.');
    fig.addEventListener('focus', function () {
      show(fig.dataset.i ? +fig.dataset.i : points - 1);
    });
    fig.addEventListener('blur', hide);
    fig.addEventListener('keydown', function (e) {
      var i = fig.dataset.i ? +fig.dataset.i : points - 1;
      if (e.key === 'ArrowLeft') {
        show(i - 1);
        e.preventDefault();
      } else if (e.key === 'ArrowRight') {
        show(i + 1);
        e.preventDefault();
      }
    });
    plot.appendChild(s);
    plot.appendChild(tip);
    fig.appendChild(plot);
    return fig;
  }
  function grid(s, box, y, ticks, fmt) {
    ticks.forEach(function (t) {
      s.appendChild(svg('line', { class: 'grid', x1: box.left, x2: box.right, y1: y(t), y2: y(t) }));
      var n = svg('text', { class: 'tick', x: box.left - 6, y: y(t) + 4, 'text-anchor': 'end' });
      n.textContent = fmt(t);
      s.appendChild(n);
    });
  }
  function areas(r) {
    var k = D.classes.length,
      n = r.held.length / k;
    return chart(
      'What it held',
      'Weights at each month end.',
      n,
      function (s, x, box) {
        var y = function (v) {
            return box.bottom - v * (box.bottom - box.top);
          },
          base = new Array(n).fill(0);
        grid(s, box, y, [0, 0.5, 1], function (t) {
          return pct(t, 0);
        });
        for (var j = 0; j < k; j++) {
          var up = '',
            down = '',
            some = false;
          for (var i = 0; i < n; i++) {
            var w = r.held[i * k + j] / 1000,
              a = base[i];
            if (w > 0.0005) some = true;
            base[i] = a + w;
            up += (i ? 'L' : 'M') + x(i).toFixed(1) + ',' + y(base[i]).toFixed(1);
            down = 'L' + x(i).toFixed(1) + ',' + y(a).toFixed(1) + down;
          }
          if (some) s.appendChild(svg('path', { class: 'area', d: up + down + 'Z', fill: 'var(--s' + (j + 1) + ')' }));
        }
        return y;
      },
      function (i) {
        return D.classes.map(function (c, j) {
          return [c, pct(r.held[i * k + j] / 1000, 1), j + 1];
        });
      },
    );
  }
  function growth(r) {
    var a = r.growth,
      b = D.benchmark.growth,
      top = Math.max(Math.max.apply(null, a), Math.max.apply(null, b)),
      low = Math.min(1, Math.min.apply(null, a));
    var step = top > 5 ? 2 : top > 2.6 ? 1 : 0.5,
      ticks = [];
    for (var t = Math.floor(low / step) * step; t < top + step * 0.5; t += step) ticks.push(t);
    return chart(
      'Growth of $1',
      'After costs, against the policy benchmark.',
      a.length,
      function (s, x, box) {
        var lo = ticks[0],
          hi = Math.max(ticks[ticks.length - 1], top),
          y = function (v) {
            return box.bottom - ((v - lo) / (hi - lo)) * (box.bottom - box.top);
          };
        grid(s, box, y, ticks, function (t) {
          return '$' + num(t, step < 1 ? 1 : 0);
        });
        [
          [b, 2],
          [a, 1],
        ].forEach(function (l) {
          s.appendChild(
            svg('path', {
              class: 'line',
              stroke: 'var(--s' + l[1] + ')',
              d: l[0]
                .map(function (v, i) {
                  return (i ? 'L' : 'M') + x(i).toFixed(1) + ',' + y(v).toFixed(1);
                })
                .join(''),
            }),
          );
        });
        return y;
      },
      function (i) {
        return [
          [r.name, '$' + num(a[i], 2), 1],
          ['Policy benchmark', '$' + num(b[i], 2), 2],
        ];
      },
    );
  }
  function table(heads, rows, words) {
    var wrap = el('div', 'scroll'),
      t = el('table'),
      h = el('tr'),
      body = el('tbody'),
      head = el('thead');
    heads.forEach(function (x, i) {
      h.appendChild(el('th', i === words ? 'text' : '', x));
    });
    head.appendChild(h);
    t.appendChild(head);
    rows.forEach(function (r) {
      var tr = el('tr');
      r.forEach(function (c, i) {
        var td = el(i ? 'td' : 'th', i === words ? 'text' : '', c);
        if (!i) td.scope = 'row';
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
    t.appendChild(body);
    wrap.appendChild(t);
    return wrap;
  }
  var amount = 10000;
  function open(key) {
    picked = key;
    var r = byKey[key],
      d = $('detail');
    d.hidden = false;
    d.textContent = '';
    Object.keys(items).forEach(function (k) {
      items[k].querySelector('.pick').setAttribute('aria-pressed', k === key ? 'true' : 'false');
    });
    d.appendChild(el('h3', '', r.name));
    d.appendChild(el('p', 'muted', r.text));
    var ask = el('label', 'amount', 'Amount to invest, $'),
      box = el('input');
    box.type = 'number';
    box.min = 0;
    box.step = 1000;
    box.value = amount;
    ask.appendChild(box);
    d.appendChild(ask);
    var slot = el('div');
    d.appendChild(slot);
    function holdings() {
      slot.textContent = '';
      slot.appendChild(
        table(
          ['Fund', 'What it holds', 'Weight now', 'Dollars', 'On ' + D.then],
          r.funds.map(function (f) {
            return [D.funds[f[0]][0], D.funds[f[0]][1], pct(f[1], 1), usd(f[1] * amount), pct(f[2], 1)];
          }),
          1,
        ),
      );
    }
    box.addEventListener('input', function () {
      var x = parseFloat(box.value);
      amount = isFinite(x) && x >= 0 ? x : 0;
      holdings();
    });
    holdings();
    var two = el('div', 'two');
    two.appendChild(areas(r));
    two.appendChild(growth(r));
    d.appendChild(two);
    var keys = Object.keys(D.measures).filter(function (k) {
        return k in D.benchmark.m;
      }),
      more = el('details', 'numbers');
    more.appendChild(el('summary', '', 'Every measure, against the policy benchmark'));
    more.appendChild(
      table(
        ['Since ' + D.record + ', after costs', r.name, 'Benchmark'],
        keys.map(function (k) {
          var m = D.measures[k];
          return [m[0], F[m[1]](r.m[k]), F[m[1]](D.benchmark.m[k])];
        }),
      ),
    );
    d.appendChild(more);
  }
  list.addEventListener('click', function (e) {
    var b = e.target.closest('.pick');
    if (!b) return;
    open(b.parentNode.dataset.key);
    $('detail').scrollIntoView({
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
      block: 'start',
    });
  });
  $('more').addEventListener('click', function () {
    all = !all;
    update(true);
  });
  $('controls').addEventListener('input', function () {
    update(false);
  });
  update(false);

  // -- the frontier and its slider --
  function move() {
    var h = $('horizon').value,
      limits = $('limits').value,
      p = D.curves[h][limits][+$('step').value],
      w = p.slice(3).concat([0]),
      box = $('picked');
    box.textContent = '';
    box.appendChild(stack(w, 'Weights'));
    box.appendChild(el('p', '', said(w) + '.'));
    var z = 1.6448536,
      loss = z * p[0] - p[2],
      facts = el('div', 'facts');
    [
      ['Expected return a year', pct(p[1])],
      ['Expected volatility', pct(p[0])],
      ['Expected Sharpe ratio', num((p[2] - D.cash[h]) / p[0], 2)],
      ['Loss in a bad year, one in 20', pct(loss)],
    ].forEach(function (f) {
      var c = el('div');
      c.appendChild(el('span', 'muted', f[0]));
      c.appendChild(el('strong', '', f[1]));
      facts.appendChild(c);
    });
    box.appendChild(facts);
    document.querySelectorAll('.horizon').forEach(function (b) {
      b.hidden = b.dataset.h !== h;
    });
    var fig = document.querySelector('.horizon[data-h="' + h + '"] figure');
    if (!fig) return;
    var data = JSON.parse(fig.querySelector('.chart-data').textContent),
      dot = fig.querySelector('.here');
    dot.setAttribute('cx', data.x[2] + ((p[0] - data.x[0]) * (data.x[3] - data.x[2])) / (data.x[1] - data.x[0]));
    dot.setAttribute('cy', data.y[2] + ((p[1] - data.y[0]) * (data.y[3] - data.y[2])) / (data.y[1] - data.y[0]));
  }
  if ($('step')) {
    ['horizon', 'limits', 'step'].forEach(function (id) {
      $(id).addEventListener('input', move);
    });
    move();
  }
})();
