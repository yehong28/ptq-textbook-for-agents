# AVXqDYsi04  Under review as a conference paper at ICLR 2027

table(8, "Table 2", [
    {"benchmark":"LIBERO Spatial"},
    {"benchmark":"LIBERO Object"},
    {"benchmark":"LIBERO Goal"},
    {"benchmark":"LIBERO Long"},
    {"benchmark":"LIBERO Avg."},
], [
    ({"method":"AWQ W2, A16"}, "37.6 93.0 74.6 59.4 66.15"),
    ({"method":"RTN W2, A16 RTN W2, A16"}, "37.4 91.0 81.8 47.2 64.35"),
    ({"method":"RTN W2, A16 ⌞ + rot."}, "81.2 96.2 91.2 87.4 89.00"),
    ({"method":"Redistributed W2, A16"}, "45.4 95.4 86.8 70.4 74.50"),
    ({"method":"Redistributed W2, A16 ⌞ + tail-guided rot."}, "88.2 98.6 95.0 87.0 92.20"),
    ({"method":"Redistributed W2, A16 ⌞ + A4 (CRAFT)"}, "95.8 98.6 97.6 91.6 95.90"),
],
    model="GR00T N1.5",
    metric="Success rate",
    direction="higher",
    unit="%")

table(8, "Table 3", [
    {"benchmark":"LIBERO Spatial"},
    {"benchmark":"LIBERO Object"},
    {"benchmark":"LIBERO Goal"},
    {"benchmark":"LIBERO Long"},
    {"benchmark":"LIBERO Avg."},
], [
    ({"method":"W4A4","protocol":"Action head with FP16 backbone, no caching"}, "94.0 98.0 97.8 92.0 95.45"),
    ({"method":"W3A4","protocol":"Action head with FP16 backbone, no caching"}, "95.6 96.4 97.2 92.0 95.30"),
    ({"method":"W2A4 (CRAFT)","protocol":"Action head with FP16 backbone, no caching"}, "95.8 98.6 97.6 91.6 95.90"),
],
    model="GR00T N1.5",
    metric="Success rate",
    direction="higher",
    unit="%")

coverage("Tables 2 and 3 include the GR00T head ablations and the no-cache precision ladder. The interleaved Table 1 model columns, backbone panel, other ablations and deployment results are omitted.")
