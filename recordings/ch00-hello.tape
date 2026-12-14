# 녹화 환경 확인용 예시 장면. 패키지 골격이 생기기 전이라 mie 명령은 쓰지 않는다.
Output recordings/out/ch00-hello.webm
Output recordings/out/ch00-hello.mp4

Set Shell "bash"
Set FontFamily "Noto Sans Mono CJK KR"
Set FontSize 20
Set Width 1000
Set Height 420
Set Padding 20
Set TypingSpeed 60ms
Set Theme "Dracula"

# 녹화 전용 프롬프트. 개인 경로와 호스트명은 화면에 나오지 않게 한다.
Hide
Type "export PS1='lab$ ' && cd /work && clear"
Enter
Sleep 300ms
Show

Type "echo 안녕하세요, 녹화 환경입니다"
Enter
Sleep 600ms
Type "uname -m"
Enter
Sleep 600ms
Type "python3 --version"
Enter
Sleep 1s

Screenshot recordings/out/ch00-hello.png
Sleep 500ms
