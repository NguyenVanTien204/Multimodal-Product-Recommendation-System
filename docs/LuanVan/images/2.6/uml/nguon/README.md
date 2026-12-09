# Sơ đồ UML mục 2.6

Mã nguồn PlantUML của các hình trong `../` (PNG). Sửa file `.puml` rồi vẽ lại:

    java -jar plantuml.jar -charset UTF-8 -tpng *.puml

Cần Java và `plantuml.jar` (>= 1.2024.7). Các sơ đồ lớp, thành phần, triển khai, use case dùng bộ dàn trang
Smetana (`!pragma layout smetana`) nên không cần cài Graphviz. `style.puml` chứa kiểu chung (trắng đen, font Arial).
