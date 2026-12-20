# Ứng dụng giải thuật A* và ACO cho TSP

## Giới thiệu

Đây là dự án môn học Trí tuệ nhân tạo, tập trung vào việc ứng dụng các thuật toán tìm kiếm và tối ưu hóa để giải quyết bài toán Người du lịch (Traveling Salesperson Problem, TSP).

Ứng dụng triển khai hai hướng tiếp cận chính: tìm kiếm có thông tin bằng A* và tối ưu hóa dựa trên đàn kiến (Ant Colony Optimization, ACO).

Chương trình cung cấp giao diện đồ họa cho phép lựa chọn thuật toán, tùy chỉnh tham số, mô phỏng quá trình tìm kiếm và theo dõi kết quả thực nghiệm.

## Chi tiết chức năng

| Hạng mục | Chức năng |
|---|---|
| **TSP Modeling** | Mô hình hóa bài toán, quản lý dữ liệu và tính toán khoảng cách EUC_2D, GEO |
| **Search Algorithms** | Triển khai UCS, Greedy BFS, A* và heuristic MST |
| **Ant Colony Optimization** | Triển khai AS, ACS, MMAS với các tham số tùy chỉnh |
| **Graphical Interface** | Giao diện PyQt6, hiển thị bản đồ thành phố và chu trình tìm kiếm |
| **Simulation** | Chạy, tạm dừng và thực hiện từng bước mô phỏng |
| **Experiments** | Thực nghiệm, thống kê, xuất dữ liệu và trực quan hóa kết quả |
| **Automated Testing** | Kiểm thử các thành phần bằng pytest |

## Cấu trúc mã nguồn

| Thư mục / Tệp | Chức năng |
|---|---|
| `algorithms/` | Các thuật toán tìm kiếm và ACO |
| `core/` | Mô hình TSP và các chỉ số đánh giá |
| `datasets/` | Các bộ dữ liệu thực nghiệm |
| `experiments/` | Thực nghiệm và biểu đồ |
| `tests/` | Bộ kiểm thử tự động |
| `ui/` | Giao diện đồ họa |
| `main.py` | Chương trình chính |

---

# Miscellaneous

## Thành viên thực hiện

| Thành viên | Nhiệm vụ |
|---|---|
| **Lê Văn Minh** | Báo cáo và tài liệu |
| **Trần Hoàng Đức** | Giao diện, kiểm thử, thực nghiệm và trực quan hóa |
| **Nguyễn Anh Phú** | Triển khai các biến thể ACO |
| **Vương Nguyễn Minh Nhật** | Mô hình hóa và dữ liệu |
| **Đặng Quốc Duy** | UCS, Greedy BFS, A* và heuristic MST |
