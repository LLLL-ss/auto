# 车载服务端 API 说明书

适用版本 **1.2.0** · 更新协议 1 · Windows 车载端 · 2026-12-17

## 1\. 连接与安全

|入口|默认地址|用途|
|-|-|-|
|网页|`http://车载端IP:8090/`|本机控制台，刷新会维持网页控制心跳|
|诊断|`http://车载端IP:8090/static/diagnostics.html`|只读监测，不维持控制心跳|
|HTTP API|`http://车载端IP:8090/api/`|UTF-8 JSON，文件接口使用二进制|
|TCP、UDP|车载端 IP 的 8002 端口|AT 行驶指令、状态和拒绝回报|
|CARLA 专用|127.0.0.1 的 28002、28090、18080 端口|AT、网页和 MJPEG，默认不启用更新|

端口以车载启动窗口和 config.ini 为准。HTTP 请求使用明确的 Content-Length，不支持分块上传。普通控制请求体保持在 64 KiB 以内。除更新协议外，原有网页、操车、AT、文件接口没有用户认证。只在受控专网或 VPN 上使用，防火墙只放行可信主机。更新认证可验证内容和身份，HTTP 本身不加密。不要把控制端口暴露到公网。

**安全边界**　指令入队、串口写入和车辆实际执行是三个不同阶段。服务端的挡位与运动状态来自已写指令。即使显示空挡、已刹车，也需要现场确认车速为零、车辆可靠固定。重启期间软件急停接口会暂时不可用，须保留独立的现场停车措施。

### 只读检查

在车载电脑上用 PowerShell 执行以下命令。客户端访问时将主机换成车载服务端地址。

\~\~\~powershell
$base = 'http://127.0.0.1:8090'
$s = Invoke-RestMethod -Uri "$base/api/diagnostics?since=0"
$s | Select-Object version, control, upper\_enabled, human\_takeover, queued, watchdog\_s
$s.serial
$s.vehicle
\~\~\~

## 2\. 状态和诊断

|路径|方法|参数及返回|心跳|
|-|-|-|-|
|/api/state|GET|可选 since，直接返回状态、version、update\_enabled、network、shared\_file、receive\_dir|刷新网页心跳|
|/api/diagnostics|GET|可选 since，直接返回状态、version、network、server\_time、unix\_ms、session、raw、commands、last\_rejection、inflight、projected\_gear、events\_truncated|无|
|/api/remote/state|GET|返回 ok 和 state，后者含 vehicle、control、upper\_enabled、human\_takeover、queued、stamp|无|
|/api/ports|GET|返回 ports、current、baud、simulated，单个串口含 device 和 description|无|
|/api/log|GET|下载当前会话的 CSV，找不到返回 404|无|

* since 为非负十进制事件编号，首次用 0，以后用上次的 event\_seq。events 最多返回最近 200 条，含 id、t、kind、source、command、detail。重启后事件编号重新开始，发现会话更换时从 0 读起。
* serial 含 port、baud、connected、message、simulated。peer 含 source、age\_s、online，最近 3 秒收到上位机消息才标为在线。network 含 tcp\_port、udp\_port、addresses、errors。
* control 为 network 或 local。upper\_enabled 表示是否授权上位机，human\_takeover 表示驾驶员接管。授权开启且 control 为 network、无人工接管才允许普通上位机指令。权限与客户端的自动输出开关独立。
* vehicle 包含 gear、motion、throttle、brake、steer、pending\_steer、reply、reply\_age\_s 等。gear 为 D、N、R 或 ?。motion 为 rolling、stopped、braked、estop 或 unknown。steer 正值向左，负值向右。queued 包含待发、正在写入和待发急刹。stamp 用于同一服务端运行期间跨 HTTP 与 AT 回报排序，旧消息应丢弃。
* counters 包含 rx、tx、rejected 和 serial\_errors。diagnostics.raw 中的 steering\_wheel 和 brake\_pressure 是未经标定的原始读数，含 value、at、age\_s。RX 表示收到，TX 表示写入，REJ 表示拒绝，VEH 是下位机回传。

## 3\. 遥控、权限和设置

### POST /api/remote

客户端必须显式附带 source 为 upper，网页使用 web，缺省按旧网页处理。source 仅作分流。下例只请求状态，会更新上位机心跳并安排串口查询。无心跳监控请改用上一节的诊断接口。

\~\~\~json
{"source":"upper","action":"status"}
\~\~\~

成功返回 HTTP 200，字段为 ok、sent、state。sent 是本次接受的 AT 文本列表，允许为空。state 格式同 /api/remote/state。失败一般返回 400，包含 ok=false、error 和可用于同步的 state。不得把超时当作指令未执行而盲目重复点击。

|action|行为|
|-|-|
|status|查询 AT+STA，不接管|
|left / right / center|左右每次调整 2 单位，反向先过回正，center 直接回正|
|drive / neutral / reverse|前进挡、空挡、倒挡，切换方向先挂空挡|
|start / unbrake|AT+C200，松刹车并施加起步油门，unbrake 允许空挡|
|faster / slower / release|活动油门数值减 10、加 10、松油门至 254，保持人工油门下限|
|brake / estop|AT+B1，优先急刹并清除待发动作。急刹独立于普通授权|
|tap|AT+B250，点刹|
|park|松油门、急刹、回正、挂空挡，需相应控制权|
|takeover|网页专用，切换人工接管。接管本身不制动，接管期间自动停车看门狗暂停|
|handback|网页专用，允许上位机控制时交还。不会自动开启自动驾驶|
|connect\_handback|仅在客户端显式连接的首次安全回报后申请。要求已授权、串口在线、无人接管、无待发或在途动作且处于 stopped 或 braked，周期轮询不得调用|

网页车辆操作、网页手工操车、人工接管或关闭授权可切至本机。客户端遥控和停车保持上位机控制权。网页查询、客户端查询和诊断不触发接管。控制方失联且仍在行驶时，服务端按 watchdog\_s 自动停车，人工接管期间由驾驶员负责。

|路径|方法和请求体|行为|
|-|-|-|
|/api/send|POST `{"text":"STA"}`|网页手工指令，可省略 AT+。查询不接管，其他车辆动作按本机处理。返回 ok、sent|
|/api/serial|POST，port 为串口名，baud 为波特率|切换并保存串口。模拟模式不可切换，保存失败可能返回 200 及 warning|
|/api/settings|POST，可选 watchdog\_s、enforce、allow\_upper\_machine|看门狗秒数限制 0 至 30，0 会关闭。后两项必须使用 JSON 布尔值。写回 config.ini，实车应保持违规拦截和失联保护|

### TCP / UDP AT 接口

TCP 使用长连接，按 CR、LF 或 CRLF 分行，UDP 每报文可含多行，末行可无结束符。网络请求必须带 AT+。回包以 CRLF 结尾，UDP 回到来源端口，TCP 走原连接。下位机异步回传转给最近的上位机。建议以 AT+STA 作为低频心跳，默认客户端间隔 1 秒，车载看门狗默认 2 秒。串口未连接时，状态查询可能无应答。

|指令|含义|
|-|-|
|AT+STA|状态查询，回 STA，后续可能还有下位机原文|
|AT+D249 / AT+B249 / AT+R249|前进、空挡、倒挡，换挡间隔至少 0.5 秒|
|AT+Cn / AT+Yn|起步、油门。数值越小驱动力越大。活动上限 253，Y254 松油门。实际最小值由服务端规则及挡位决定，手工遥控与自动行驶限制不同|
|AT+Bn|比例制动，范围 0 至 254，0 松刹车，1、249、250 为保留值。旧版 AT+Xn 仅兼容普通刹车值，使用 1、249 或 250 会被拒绝|
|AT+B1 / AT+B250|急刹、点刹|
|AT+TM / AT+TLn / AT+TRn|回正、左转、右转。协议范围 0 至 30，日常转向受配置限制|

示例回报

\~\~\~text
STA G=N Y=? X=? T=M SER=OK UPPER=1 CTRL=NET HUMAN=0 MOTION=estop PENDING\_T=? QUEUED=0 STAMP=12345678
\~\~\~

SER 表示 OK、SIM 或 DOWN。UPPER 表示授权，CTRL 表示 NET 或 LOCAL，HUMAN 表示人工接管。拒绝格式为 ERR、原指令和原因，控制权拒绝另带 STAMP。普通写入不保证有逐条成功回执。不要用 socket 发送成功判断车辆已动作。

## 4\. 文件、日志与诊断上传

|入口|请求|成功结果|
|-|-|-|
|GET /api/files/list|无参数|ok、files，列表项含 name、size 和 source，来源为 log 或 shared|
|GET /api/files/download/{name}?source=log|URL 编码文件名，可选 shared|二进制文件或 CSV。shared 只允许当前选择的文件。按请求开始时的长度下载|
|POST /api/files/select|仅 127.0.0.1 且带 X-Local-Dialog: 1|打开车载电脑本地选择窗口，返回 ok、name。更新密钥不可分享|
|POST /api/files/clear|同上|取消分享，返回 ok、name|
|POST /api/files/check|空请求体|ok、ready。接收忙时返回 409，不会预留接收位置|
|POST /api/files/upload|application/octet-stream 二进制清单协议|ok、path、bytes、entries。保存至车载目录下的“文件传输/接收”，同名自动编号|
|POST /api/diagnostics/upload?filename={name}|直接发送非空文件原始字节，最多 64 MiB|ok、filename、bytes、path。支持 CSV、JSON、LOG、MP4、TXT、ZIP，禁止路径|

文件夹协议按顺序拼接三个部分。第一部分为单行 UTF-8 JSON 数组及结尾 LF，每项为 \[相对路径, 字节数, 修改时间纳秒]，目录大小填 -1，父目录先出现，使用正斜杠分隔路径。清单不超过 16 MiB，最多 10 万项，只允许一个顶层项目。第二部分按清单顺序连续发送所有文件原始字节，总计最多 4 GiB。最后追加前两部分 SHA-256 的 32 个原始字节。接收程序先写临时目录，校验完成后发布。**通过普通文件接口上传 ZIP 不会安装或运行其中的程序。**

## 5\. 更新服务端

### 首次配对和日常更新

1. 已有旧服务端的车载电脑只需做一次配对。先将车辆安全停稳并固定，退出旧服务端，备份原程序和配置。通过可信介质把配对 ZIP 解压到已有车载服务端目录，使 run.py、patch\_host.py、update.key 与原 config.ini 同层，合并 vserver 目录。不要删除原 vendor、配置和日志。配对包不包含 Python 和串口依赖。
2. 用“启动车载服务端.cmd”启动。启动窗口应显示“配对更新：已启用”，网页的“串口与设置”下也可查看版本和配对状态。直接执行 python -m vserver、缺少密钥或使用 --carla 时不会启用远程更新。可先用“启动车载服务端.cmd --sim”离线演练。模拟模式不接串口，但可能监听局域网，请在隔离环境演练。
3. 客户端打开“车辆接入”，在设置中核对服务端接口主机和端口。现场确认安全停车、挂空挡、回正并固定车辆，断开车辆控制连接。点击“更新服务端…”并核对目标。更新只使用已设置的 HTTP 主机和端口，不打开车辆控制连接。演练开关只影响行驶指令，更新仍指向所填主机。
4. 客户端自动计算本地项目“车载服务端/vserver”程序和网页的摘要，匹配时跳过。单个静态文件新增或替换时在线生效，浏览器刷新后可见。其他改动先在同盘候选目录校验，完成退出停车后短暂重启。先前为本机控制时仍由本机控制。新版通过签名状态自检、网络端口和启动停车检查后才确认。请等客户端显示已验证的版本和摘要再重新连接，自动驾驶需手动开启。
5. 新版启动失败或在 22 秒内未提交就绪标记时，监护程序尝试恢复上一版。若切换途中断电，下次通过原启动脚本启动时会检查 .updates/pending 并尝试恢复。退出停车写入失败会取消切换并停止服务，须排查现场和串口。磁盘损坏、断电或网络中断时，先确认车载端真实状态，切勿凭超时推断已经回滚。

保护范围包括 config.ini、vendor、python、logs、文件传输、密钥和启动程序。它们位于 vserver 外，在线推送不会替换它们。vserver 内仅存程序文件，手工修改的程序会在下一次整包切换时被替换。更新组件 patch\_host.py 或 run.py 自身变更需要重新离线安装。若需主动恢复旧应用，可在客户端恢复已验证的旧版 vserver 源码，再经相同的签名流程推送。

### 可重复调用的命令行

从自动驾驶项目根目录执行以下 PowerShell 命令。可将命令行用于后续由助手执行的推送。只读查询不会发送操车指令。

\~\~\~powershell
$tool = '.\\01\_软件\\rural\_av\_sim\\ruralav\\vehicle\\server\_update.py'
$vehicleHost = '192.168.1.101'  # 以车辆接入设置为准
\& 'E:\\Python\\python.exe' $tool --host $vehicleHost --port 8090 --status
# 仅在现场确认停稳并固定后执行下一条
\& 'E:\\Python\\python.exe' $tool --host $vehicleHost --port 8090 --push-parked
\~\~\~

需重新制作配对包时，执行以下命令并指定一个尚不存在的 ZIP 文件。工具首次生成 32 字节随机密钥，此后沿用本机密钥。

\~\~\~powershell
\& 'E:\\Python\\python.exe' $tool --bootstrap "$env:LOCALAPPDATA\\RuralAV\\首次配对.zip"
\~\~\~

客户端密钥保存在 %LOCALAPPDATA%\\RuralAV\\vehicle-update.key，服务端使用安装目录内的 update.key。配对包本身包含长期更新权限，只通过可信介质传递，切勿放进公共仓库或使用普通明文文件传输接口分发。建议限制两端文件访问权限，安装后妥善保管配对包。密钥疑似泄露时先在车载端停服并停用旧密钥，将客户端旧密钥移出该路径，用新文件名重新生成配对包并离线替换两端授权。密钥持有者可更新可执行程序，请只向可信维护者授权。

### GET /api/update/status?nonce={随机数}

nonce 为客户端每次新生成的 16 字节随机数，转成 32 个小写十六进制字符。只读接口返回 HTTP 200、ok、state 和 proof。未配对返回 403，旧版可能返回 404。state 包含以下字段。

|字段|说明|
|-|-|
|protocol、version|更新协议整数 1 和应用版本号|
|build|当前应用规范化内容的 SHA-256 小写十六进制，区别同版本号下的不同补丁|
|challenge|服务端生成的 32 字节随机数，以 64 个小写十六进制字符表示。最多有效 60 秒，已验证请求会消耗挑战值，发起更新前重新查询|
|blocked|空串表示通过当前检查，非空时显示暂不可更新的原因。提交前会重新检查|
|result|初始为空，live 为网页已更新，switching 和 checking 为切换中，updated 为新版已通过启动检查，rollback 为已回退|
|simulated|布尔值，当前是否模拟车辆|

签名中的 JSON 统一使用 Python 表达式 json.dumps(obj, ensure\_ascii=False, sort\_keys=True, separators=(',', ':')).encode('utf-8')。SHA256 和 HMAC-SHA256 输出均为小写十六进制，密钥 K 是原始 32 字节。各字段之间用一个 LF 分隔，不加末尾换行。客户端先以恒定时间比较验证 proof，确认成功再发送补丁。

\~\~\~text
proof = HMAC-SHA256(K, ASCII("status\\n" + nonce + "\\n" + SHA256(JSON(state))))
\~\~\~

### POST /api/update/apply

请求体 body 是规范化 JSON 对象，键为相对 vserver 的文件名，值为完整 UTF-8 文件文本，保持换行。只允许顶层 Python 文件及 static 下一级的 HTML、CSS、JS、SVG。必须包含核心模块和两个网页，最多 160 项、4 MiB。路径、嵌套目录、保留名、重复名、空文件、语法错误和非规范编码会被拒绝。请求头含 Content-Type: application/json、Content-Length 和 X-Update-Signature。

\~\~\~text
target = SHA256(body)
X-Update-Signature = HMAC-SHA256(K, ASCII("apply\\n" + challenge + "\\n" + build + "\\n" + target))
\~\~\~

在接收文件、串口离线、已有 TCP 控制连接、上位机静默不足 3 秒、人工接管、启动或退出停车保护关闭、挡位非空挡、制动或回正未完成、命令仍在队列或写入时，推送会被阻止。更新切换期间服务仍在线时保留查询和急刹，拒绝行驶、接管和设置变更。程序重启存在短暂服务空档。

|HTTP|结果与处理|
|-|-|
|200|mode 为 unchanged 或 live，附目标 build|
|202|mode 为 restart，已接受切换请求，仍需轮询并验证最终版本|
|400|请求格式、路径或 Python 语法错误|
|403|未启用、签名不匹配或挑战已失效，核对地址和密钥|
|409|正在更新、文件传输忙、停车条件不满足或运行目录发生变化|
|413|大小超限或空请求体|
|500|写入失败或内部错误，核对空间和权限|

收到 200、202 或发送后失去连接时，应使用新的 nonce 轮询并验证签名。只有 result 不再处于 switching 或 checking 且 build 等于 target 才认定更新成功。不要仅根据 HTTP 接受结果或版本号判断，也不要自动重发未确认的写请求。

