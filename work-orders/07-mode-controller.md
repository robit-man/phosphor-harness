# Work Order 07: Mode Controller Implementation

## Objective
Implement the ModeController that switches the system between reactive (imitative) mode and generative (open-ended) mode, adapted from the Recursive Self-Improvement Suite's "UNLEASHED:" prefix mechanism.

## Dependencies
- Work Order 06 (Curiosity Signal) - for mode switching criteria
- Work Order 01 (Gatekeeper) - for input processing in both modes

## Specification Reference
- Recursive Self-Improvement Suite: github.com/keskival/recursive-self-improvement-suite
- Research document: `research_self_directed_behavior.md` Section 6, Mechanism 2

## Implementation Requirements

### Input Contract
```typescript
interface ModeControllerInput {
  currentMode: 'reactive' | 'generative';
  triggerSignal: string;        // e.g., "UNLEASHED:" prefix or curiosity threshold
  systemState: MemorySystemState;
}
```

### Output Contract
```typescript
interface ModeControllerOutput {
  newMode: 'reactive' | 'generative';
  switchReason: string;
  confidence: number;           // 0-1 confidence in mode switch
  transitionState: 'idle' | 'switching' | 'complete';
}
```

### Algorithm Requirements
1. Detect mode switch trigger (UNLEASHED prefix, curiosity threshold exceeded, or idle detection)
2. Transition system from reactive to generative mode (or vice versa)
3. In generative mode: DMN generates self-directed tasks and challenges
4. In reactive mode: system processes external inputs through Gatekeeper
5. Track transition state through phases
6. Prevent mode oscillation (hysteresis to avoid rapid switching)

### Integration Points
- **Gatekeeper**: In reactive mode, Gatekeeper processes incoming context normally
- **DMN**: In generative mode, DMN generates tasks via TaskGenerator (WO-09)
- **CuriositySignal**: Curiosity threshold can trigger switch to generative mode

## Test Cases
- [ ] UNLEASHED prefix triggers switch from reactive to generative
- [ ] Curiosity threshold exceeded triggers switch to generative
- [ ] Idle detection triggers switch to generative after downtime
- [ ] Hysteresis prevents rapid mode oscillation
- [ ] Transition state progresses correctly through phases

## Acceptance Criteria
- ModeController correctly detects and executes mode switches
- Hysteresis prevents rapid oscillation between modes
- Transition state is tracked accurately
- Integration with Gatekeeper and DMN is functional