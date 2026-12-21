# mapcluster-lab

Phòng thí nghiệm chính xác quy mô nhỏ cho **Map-Consistent
k-Clustering**: cho cụm lịch sử `psi`, ngân sách đổi nhãn `b`, tìm cụm
mới `phi` (tối đa `k` tâm) và ánh xạ tâm `f: C_psi -> X` sao cho số
điểm đổi nhãn dưới `f`, `Delta_f(psi, phi) = |{x : f(psi(x)) !=
phi(x)}|`, không quá `b`, cực tiểu hoá `cost_z(phi) = sum d(x,
phi(x))^z` (`max` khi `z = inf`). Gadekar, Gionis, Marette và Niessen
giới thiệu bài toán trong *Map-Consistent k-Clustering*
([arXiv:2612.30729v1](https://arxiv.org/abs/2612.30729v1), nộp
18/12/2026): từ thuật toán xấp xỉ `beta` cho k-median không ràng buộc
suy ra xấp xỉ `beta + 2` cho Map-Consistent k-Median bằng thuật toán
FORM (FindOptimalRegretMapping), kèm mở rộng k-means, thuật toán FPT
`2 + epsilon`, và thí nghiệm dữ liệu thật.

Toàn bộ chỉ dùng thư viện chuẩn Python; tối ưu chính xác bằng liệt kê
tập tâm + ánh xạ `f` và mẹo gain cho bài gán (đối chiếu vét cạn mọi
`phi` ở quy mô nhỏ), số học nguyên/`Fraction` tuyệt đối (float chỉ ở
k-median++ có seed và mô phỏng trôi thời gian Bảng 15). Repo này
**không** tái lập chứng minh hay thí nghiệm dữ liệu thật của bài báo;
nó chứng nhận các trường hợp nhỏ bằng liệt kê đầy đủ, kiểm toán
FORM/GMR/Lemma 1, đo giá nhất quán, và khám phá hai hướng bài báo để
ngỏ ở kết luận: cấm gộp (`f` đơn ánh) và cho tách cụm (split).

## Phạm vi đọc bài báo

Đã đọc abstract và toàn văn HTML Mục 1–7: Định nghĩa 1–3 (label/map,
`Delta_f`), GMR + Định lý 1 (Mục 4.1), FORM + Algorithm 1 + MCKP +
Lemma 1 + Định lý 2/Hệ quả 1–2 (Mục 4.2), Định lý 4/Hệ quả 3 cho
`(k, z)`/k-means, thuật toán FPT Định lý 5–6 (Mục 5.2–5.3, chỉ đọc
phát biểu và ý chính), thí nghiệm Mục 6 và kết luận Mục 7. Chưa đọc
phụ lục chứng minh (A–D), gồm thuật toán k-center 3-xấp xỉ ở Phụ lục
C và chi tiết heuristic FID. Tâm phải thuộc `X` như bài báo; điểm có
thể mang trọng số cho chi phí nhưng vi phạm luôn đếm theo điểm.

## Cài đặt và chạy

```bash
python3 -m unittest discover -s tests          # 27 test, ~16 giây
python3 benchmarks/bench_mapcluster.py          # 15 bảng, ~76 giây
```

Không cần cài đặt; import trực tiếp `mapcluster_lab.core`.

## Phát hiện chính (chính xác tuyệt đối trừ khi ghi khác)

- **Ngân sách đa số: map chạm tối ưu không ràng buộc rất sớm.** Với
  bất kỳ `phi` tối ưu không ràng buộc nào, ánh xạ mỗi cụm lịch sử tới
  tâm chứa đa số điểm của nó giữ ít nhất `ceil(|H_i|/k)` điểm, nên
  `b >= n - sum_i ceil(|H_i|/k)` luôn đủ để OPT map = OPT không ràng
  buộc — mạnh hơn hẳn `b = n` hiển nhiên. Quét vét cạn mọi instance
  đường thẳng `n = 5, k = 2` (36.960 instance, vị trí đa tập trong
  `0..6`): map chạm U tại `b <= 2` trong **100%** instance
  (b = 0/1/2: 3.532/22.304/11.124), trong khi label cần tới `b = 5`
  và chỉ 16.614/36.960 instance chạm U tại `b <= 2`.
- **Giá nhất quán không bị chặn khi nhãn lịch sử đan xen, và label
  đắt hơn map theo cấp số nhân ngân sách.** Họ shift `k = 1` (1 điểm
  ở 0, 9 điểm ở 10): map đạt U = 10 ngay `b = 0` (`f` dời tâm duy
  nhất), label kẹt ở 90 cho tới `b = 9`, chỉ xuống 10 tại `b = 10`.
  Họ interleaved (mỗi cụm lịch sử nửa ở 0 nửa ở 10, U = 0): OPT map
  giảm tuyến tính 50, 40, ..., 0 theo `b` — không ngân sách nhỏ nào
  cứu được nhãn đan xen. Vét cạn `n = 5, k = 2`: tỉ số tệ nhất
  OPT-map/U là 12 tại `b = 0`, 7 tại `b = 1`, đúng 1 từ `b = 2`;
  OPT-label/OPT-map tệ nhất 17 tại `b = 1` và 13 tại `b = 2`.
- **OPT(b) không lồi, nhưng mapping làm nó gần lồi.** Giá trị biên của
  một lần đổi nhãn nữa có thể *tăng* theo `b`: xảy ra ở 1.636/36.960
  instance (4,4%) cho map nhưng 19.064/36.960 (51,6%) cho label.
  Đừng kỳ vọng lợi ích giảm dần khi cấp ngân sách cho label-consistent.
- **FORM thực tế xa cận `beta + 2`.** Với `sigma` tối ưu chính xác
  (`beta = 1`, cận 3): tỉ số FORM/OPT-map trung vị 1,000, p90 <=
  1,18, tệ nhất 5/3 trên 6 họ instance ngẫu nhiên `n = 12, k = 2–3`
  (voronoi/random/shift); vét cạn `n = 5, k = 2` tệ nhất đúng **2**
  (pos `(0,0,0,1,2)`, `b = 1`). Chất lượng `sigma` là nút thắt thật:
  greedy-farthest (heuristic kiểu k-center) có `beta` trung vị 1,381
  đẩy FORM tệ nhất lên 2,214; local-search một-swap khôi phục
  `beta` trung vị 1,000; dùng tâm lịch sử làm `sigma` cho FORM tệ
  nhất 3,524. Slack `(beta+2)/tỉ số` tối thiểu vẫn >= 1,57 mọi nguồn
  `sigma` đo được.
- **FORM và GMR cho cùng một chi phí; MCKP mua thời gian, fallback
  mua phần còn lại.** Regret không âm nên cực tiểu hoá trên
  `|S| >= n-b` (FORM) và `|S| = n-b` (GMR đoán `k^k` ánh xạ) trùng
  nhau: chi phí FORM thô = GMR trong 186.396/186.396 trường hợp vét
  cạn. Lemma 1 (regret FORM tối thiểu toàn cục) khớp brute-force
  180/180. Điểm khác biệt duy nhất của FORM như mô tả là fallback giữ
  HIST khi rẻ hơn: nó kích hoạt 4.307/186.396 trường hợp vét cạn,
  tiết kiệm tương đối tối đa 29,4% (voronoi, `n = 12`).
- **Heuristic có `f` thắng tối ưu chính xác không `f`.** Trên instance
  shift `n = 12, k = 3`, FORM rẻ hơn OPT label chính xác trong
  318/360 trường hợp, bằng 31, đắt hơn chỉ 11 — tái hiện định tính
  phát hiện thực nghiệm của bài báo ở quy mô liệt kê được. Ngân sách
  để vào trong 10% của U: map trung vị `b = 3`, label trung vị
  `b = 7` (tối đa 6 so với 12).
- **Gộp cụm có giá trị thật; tách cụm còn lớn hơn nhiều.** Cấm gộp
  (`f` đơn ánh, hướng kết luận bài báo gợi ý) làm OPT đắt hơn trong
  44/120 (`k = 2`) và 55/120 (`k = 3`) trường hợp nhãn ngẫu nhiên
  `n = 10`, tệ nhất 23/10 lần. Ngược lại cho mỗi cụm lịch sử ánh xạ
  tới tối đa 2 tâm (split-2, hướng tương lai bài báo nêu) rẻ hơn map
  trong 107–115/120 trường hợp, tệ nhất map/split-2 = 74/13 tại
  `b = 0`; họ interleaved sụp từ 50 xuống 0 ngay `b = 0`. Giới hạn
  không-tách là ràng buộc chịu lực nhất của mô hình.
- **`z = 2` và `z = inf`:** FORM analogue regret `d^2` tệ nhất
  42/19 ≈ 2,21 so cận Định lý 4 là 10,19 (`beta = 1`); analogue
  regret `d` cho k-center tệ nhất 13/7 ≈ 1,86 so cận 3 của bài báo
  (thuật toán Phụ lục C chưa đọc, analogue này là tự dựng).
- **Trôi thời gian (MC có seed, OPT chính xác từng bước):** 3 cụm
  trôi khác tốc độ, `n = 15, k = 3, b = 1`, 12 bước: tổng FORM
  281/315/238 so OPT-map 277/315/232, OPT-label = HIST
  302/341/269 — với `b = 1` label hầu như không cải thiện được HIST
  chút nào, còn FORM bám sát OPT-map.

## Cấu trúc

- `mapcluster_lab/core.py` — oracle chính xác (không ràng buộc / map /
  label, biến thể đơn ánh và split), FORM/GMR nguyên văn, nguồn
  `sigma` (chính xác, greedy, local-search, k-median++), họ instance.
- `tests/test_mapcluster.py` — 27 test: oracle đối chiếu brute-force,
  cận đa số, Lemma 1, FORM = GMR, cận `beta + 2`, vét cạn `n = 5`.
- `benchmarks/bench_mapcluster.py` — 15 bảng kết quả ở trên.

## English summary

Exact small-scale laboratory for Map-Consistent k-Clustering
(arXiv:2612.30729v1). Enumerates exact unconstrained / map-consistent
/ label-consistent optima, audits FORM and GMR against them, and
explores the paper's open directions (injective mappings, cluster
splitting). Headline findings: a majority-mapping budget
`b >= n - sum ceil(|H_i|/k)` always lets map-consistent reach the
unconstrained optimum (100% by `b <= 2` in an exhaustive `n=5, k=2`
scan, vs label needing up to `b = 5`); OPT(b) is nonconvex in 51.6%
of instances for labels but only 4.4% for mappings; FORM with exact
sigma is at most 5/3 of OPT on random `n=12` instances and exactly 2
in the exhaustive scan, far inside the `beta + 2 = 3` bound; raw
FORM and GMR costs coincide in all 186,396 exhaustive cases (the
MCKP buys polynomial time, the HIST fallback buys the rest); FORM
beats the exact label-consistent optimum in 318/360 shifted
instances; forbidding merges costs up to 23/10x, while allowing
split-2 mappings gains up to 74/13x. Standard library only; exact
integer/Fraction arithmetic except seeded sampling.
