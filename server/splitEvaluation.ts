import type { DatasetSampleRecord } from '../src/types/ishara';

export interface SignerIndependentSplit {
  train: DatasetSampleRecord[];
  val: DatasetSampleRecord[];
  test: DatasetSampleRecord[];
  signersBySplit: {
    train: string[];
    val: string[];
    test: string[];
  };
  leakageDetected: boolean;
  warnings: string[];
}

/**
 * Splits samples strictly by signerCode so the same signer never appears in more than one split.
 * Prevents signer leakage between training, validation, and test evaluations.
 */
export function buildSignerIndependentSplit(
  samples: DatasetSampleRecord[],
  ratios = { train: 0.7, val: 0.15, test: 0.15 }
): SignerIndependentSplit {
  const bySigner = new Map<string, DatasetSampleRecord[]>();
  for (const s of samples) {
    const code = (s.signerCode || 'UNSPECIFIED_SIGNER').trim();
    const arr = bySigner.get(code) || [];
    arr.push(s);
    bySigner.set(code, arr);
  }

  // Sort signers deterministically by sample count descending for balanced allocation
  const signers = Array.from(bySigner.entries()).sort((a, b) => b[1].length - a[1].length);

  const warnings: string[] = [];
  if (signers.length < 3) {
    warnings.push(
      `Only ${signers.length} distinct signer(s) available. At least 3 distinct signers are required for a leak-free train/val/test split.`
    );
  }

  const total = samples.length || 1;
  const targets = {
    train: ratios.train * total,
    val: ratios.val * total,
    test: ratios.test * total,
  };

  const buckets: {
    train: DatasetSampleRecord[];
    val: DatasetSampleRecord[];
    test: DatasetSampleRecord[];
  } = { train: [], val: [], test: [] };
  const signerLists: { train: string[]; val: string[]; test: string[] } = {
    train: [],
    val: [],
    test: [],
  };

  for (const [signerCode, signerSamples] of signers) {
    // Choose split with highest remaining deficit
    const deficits: Array<{ key: 'train' | 'val' | 'test'; deficit: number }> = [
      { key: 'train', deficit: targets.train - buckets.train.length },
      { key: 'val', deficit: targets.val - buckets.val.length },
      { key: 'test', deficit: targets.test - buckets.test.length },
    ];
    deficits.sort((a, b) => b.deficit - a.deficit);
    const chosen = deficits[0].key;
    buckets[chosen].push(...signerSamples);
    signerLists[chosen].push(signerCode);
  }

  const trainSet = new Set(signerLists.train);
  const valSet = new Set(signerLists.val);
  const testSet = new Set(signerLists.test);

  let leakageDetected = false;
  for (const s of trainSet) {
    if (valSet.has(s) || testSet.has(s)) leakageDetected = true;
  }
  for (const s of valSet) {
    if (testSet.has(s)) leakageDetected = true;
  }

  return {
    train: buckets.train,
    val: buckets.val,
    test: buckets.test,
    signersBySplit: signerLists,
    leakageDetected,
    warnings,
  };
}
