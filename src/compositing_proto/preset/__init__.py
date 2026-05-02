"""BG/FG anchor preset infrastructure (Phase 2-A v4).

라벨링 우선, 라벨 없을 시 fallback estimator로 BG anchor 결정.
FG는 현재 percentile-only (향후 facial landmark 추가 가능).
"""
