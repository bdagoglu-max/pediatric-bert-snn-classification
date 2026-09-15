# Data and privacy

No clinical text, patient-level identifiers, encounter identifiers, model prediction bundles derived from identifiable source records, or raw electronic health-record exports are included in this repository.

The code expects a local input file configured by the user. The clinical dataset used in the associated study originated from pediatric electronic health records and is subject to institutional and data-privacy restrictions.

Before running the code on another dataset, verify that `GROUP_COLUMN` identifies the grouping unit intended for leakage prevention.
