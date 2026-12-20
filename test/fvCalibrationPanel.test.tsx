import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { FvCalibrationPanel } from '../src/pages/Crypto15m';

describe('FvCalibrationPanel', () => {
  it('shows the verdict, the drift alarm and the reliability rows', () => {
    render(
      <FvCalibrationPanel
        fv={{
          n: 623, minRows: 60, verdict: 'Model does not beat the market.',
          model: { brier: 0.1951, logLoss: 0.61 }, market: { n: 623, brier: 0.1862, logLoss: 0.55 },
          reliability: [{ bucket: '0.9-1.0', n: 55, forecast: 0.961, observed: 0.818 }],
          volScale: { k: 1.9, trainRows: 415, testRows: 208, testLogLossRaw: 0.51, testLogLossScaled: 0.54, helpsOnTest: false },
          drift: { n: 100, modelBrier: 0.21, marketBrier: 0.18, behindMarket: true },
        }}
      />,
    );
    expect(screen.getByText('Model does not beat the market.')).toBeTruthy();
    expect(screen.getByText(/model BEHIND market/)).toBeTruthy();
    expect(screen.getByText('81.8%')).toBeTruthy();
    expect(screen.getByText(/no help on newest 208/)).toBeTruthy();
  });
});

