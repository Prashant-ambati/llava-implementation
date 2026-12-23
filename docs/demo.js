const $ = (s) => document.querySelector(s),
  panel = $('#controls'),
  out = $('#out')
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => '&#' + c.charCodeAt(0) + ';')
function field(key, label, value, options) {
  let elem = Array.isArray(options)
    ? '<select>' +
      options
        .map(
          (x) =>
            '<option ' +
            (value === x ? 'selected' : '') +
            '>' +
            esc(x) +
            '</option>',
        )
        .join('') +
      '</select>'
    : options === 'area'
      ? '<textarea maxlength="12000">' + esc(value) + '</textarea>'
      : '<input ' +
        (options
          ? 'type="range" min="' +
            options.min +
            '" max="' +
            options.max +
            '" step="' +
            (options.step || 1) +
            '"'
          : 'maxlength="90"') +
        ' value="' +
        esc(value) +
        '">'
  const el = document.createElement('label')
  el.innerHTML =
    label + (options?.min != null ? '<output></output>' : '') + elem
  panel.append(el)
  const input = el.lastElementChild
  input.id = key
  input.oninput = () => {
    if (el.querySelector('output'))
      el.querySelector('output').value = input.value
    render()
  }
  if (el.querySelector('output')) el.querySelector('output').value = input.value
}
const slider = (key, label, v, min, max, step = 1) =>
  field(key, label, v, { min, max, step })
const val = (k) => $('#' + k).value,
  num = (k) => +val(k)
const hero = (t, v) =>
  '<small>' + esc(t) + '</small><strong>' + esc(v) + '</strong>'
const bar = (label, x, max = 100, display = x) =>
  '<div class="line"><span>' +
  esc(label) +
  '</span><span>' +
  esc(display) +
  '</span></div><i><b style="width:' +
  Math.min(100, Math.max(0, (100 * x) / (max || 1))) +
  '%"></b></i>'
const button = (label, fn, host = panel) => {
  let b = document.createElement('button')
  b.textContent = label
  b.onclick = fn
  host.append(b)
  return b
}
const sum = (a) => a.reduce((x, y) => x + y, 0)
function rng(seed) {
  return () =>
    (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296
}
function graph(arrays) {
  const lo = Math.min(...arrays.flat()),
    hi = Math.max(...arrays.flat())
  return (
    '<svg viewBox="0 0 500 170" role="img" aria-label="Series from first to last observation">' +
    [20, 85, 150]
      .map((y) => '<path stroke="#39505e" d="M0 ' + y + 'h500"/>')
      .join('') +
    arrays
      .map(
        (a, i) =>
          '<polyline fill="none" stroke="' +
          ['#96efd1', '#ffb684', '#9db5ff'][i] +
          '" stroke-width="3" points="' +
          a
            .map((x, j) =>
              [
                5 + (490 * j) / Math.max(1, a.length - 1),
                150 - (130 * (x - lo)) / (hi - lo || 1),
              ].join(','),
            )
            .join(' ') +
          '"/>',
      )
      .join('') +
    '</svg>'
  )
}
$('#reset').onclick = () => location.reload()

field('res', 'Square resolution', '336', ['224', '336', '448', '672'])
field('patch', 'Patch width', '14', ['14', '16', '28'])
slider('images', 'Images', 1, 1, 8)
slider('text', 'Text tokens', 512, 0, 4096, 128)
field('ctx', 'Context window', '4096', ['2048', '4096', '8192', '16384'])
slider('reserve', 'Requested answer tokens', 512, 0, 4096, 64)
function render() {
  const n = Math.ceil(num('res') / num('patch')),
    v = n * n * num('images'),
    t = v + num('text'),
    cap = num('ctx')
  out.innerHTML =
    hero(
      t > cap ? 'Tokens over budget' : 'Tokens left for output',
      Math.abs(cap - t),
    ) +
    bar('Image tokens', v, cap, v) +
    bar('Text tokens', num('text'), cap, num('text')) +
    '<p>' +
    n +
    ' × ' +
    n +
    ' patches per image · ' +
    ((100 * t) / cap).toFixed(1) +
    '% context used</p><svg viewBox="0 0 320 130">' +
    Array.from(
      { length: n * n },
      (_, i) =>
        '<rect x="' +
        ((i % n) * 124) / n +
        '" y="' +
        (Math.floor(i / n) * 124) / n +
        '" width="' +
        105 / n +
        '" height="' +
        105 / n +
        '" fill="#a2ebd4"/>',
    ).join('') +
    '<text x="146" y="64" fill="white">' +
    n * n +
    ' tokens / image</text></svg>'
  const free = cap - num('text') - num('reserve')
  out.innerHTML +=
    '<p>' +
    (free < v ? 'Requested answer does not fit' : 'Answer fits') +
    ' · maximum images by resolution</p>' +
    [224, 336, 448, 672]
      .map(
        (s) =>
          s +
          ' px → ' +
          Math.max(0, Math.floor(free / Math.ceil(s / num('patch')) ** 2)),
      )
      .join('<br>')
}

render()
