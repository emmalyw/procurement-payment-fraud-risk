# Research Positioning

## Relation to the person's field

This prototype is positioned at the intersection of digital government, government procurement, supply-chain governance, and AI-supported financial fraud detection.

Government procurement systems increasingly generate structured digital traces: tender information, contract values, supplier records, invoices, approvals, and payments. These records can support more transparent and reproducible audit-prioritization research when handled carefully.

The project focuses on procurement payment risk rather than broad financial crime detection. This keeps the scope aligned with public-sector procurement and supply-chain oversight.

## Practical relevance of the problem

Procurement payment review is a practical governance problem because suspicious activity may not appear as a single obvious anomaly. Instead, it can emerge through combinations of signals such as repeated near-threshold invoices, unusual payment speed, high supplier concentration, shared account indicators, and contract-change patterns.

A small analytical prototype can help researchers explore how such indicators may be encoded, compared, and evaluated before any real-world policy or operational use is considered.

## Technical implementation ability

This repository demonstrates the ability to translate a governance research question into a complete technical workflow:

1. define a narrow procurement-payment risk problem;
2. generate reproducible synthetic data;
3. engineer interpretable features;
4. implement a transparent baseline;
5. implement a lightweight improved model;
6. evaluate with standard metrics;
7. document assumptions, limitations, and future work.

The implementation is intentionally modest. It is serious enough to show applied research capability but small enough to inspect, maintain, and run on a normal laptop.

## Positioning statement

The project should be understood as a research prototype for studying audit-prioritization methods in digital procurement payment data. It does not claim operational readiness, real-world adoption, or validated fraud detection performance.
