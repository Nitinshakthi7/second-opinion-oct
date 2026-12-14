// Deterministic teaching example shared by the introduction and the case viewer.
export function gridImage(i) {
  const image = document.createElement('canvas');
  image.width = image.height = 28;
  const c = image.getContext('2d');
  for (let x = 0; x < 28; x++)
    for (let y = 0; y < 28; y++) {
      const gap = y - 13 - Math.sin(0.25 * x + i) * 2;
      const v = (0.6 + 0.4 * Math.sin(x * 17 + y * 21 + i)) * (25 + 220 * Math.exp((-gap * gap) / 11));
      c.fillStyle = 'rgb(' + v + ',' + v + ',' + v + ')';
      c.fillRect(x, y, 1, 1);
    }
  return image;
}
export function lesson(count) {
  return {
    stub: true,
    illustrated: true,
    input_image: gridImage(5).toDataURL(),
    label: 'CNV',
    confidence: 0.62,
    probs: { CNV: 0.62, DME: 0.1, DRUSEN: 0.06, NORMAL: 0.22 },
    gradcam: null,
    neighbours: Array.from({ length: 5 }, (_, i) => ({
      image: gridImage(i).toDataURL(),
      true_label: i < count ? 'CNV' : 'NORMAL',
      train_index: i + 1,
    })),
    verdict: count >= 3 ? 'AUTO-REPORT' : 'DEFER TO CLINICIAN',
    reason:
      count >= 3
        ? 'Four cases agree and the top class leads clearly. Both conditions pass in this example.'
        : 'Only two cases agree. The rule requires a clear lead and at least three matches.',
    thresholds: { margin: 0.2, agreement: 3 },
  };
}
