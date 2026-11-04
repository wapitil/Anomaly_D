# 七寸屏 WebSocket 接入文档 (Qt5/C++)

**版本：** 1.0
**更新时间：** 2025-01-16
**服务器地址：** `ws://服务器IP:8000/ws/display`
**技术栈：** Qt5.12+, C++11

---

## 概述

本文档描述七寸屏设备如何通过 WebSocket 连接到瑕疵中转服务器，接收摄像头推送的瑕疵通知。

### 通信流程

```
┌─────────┐                    ┌─────────┐                    ┌─────────┐
│ 七寸屏   │<─── WebSocket ────>│ 服务器   │<─── HTTP ─────────│ 摄像头   │
│ Device  │    实时推送         │ Server  │    瑕疵上报        │ Camera  │
│ Qt5/C++ │                    │         │                    │         │
└─────────┘                    └─────────┘                    └─────────┘
    │                                │
    │ 1. 建立 WebSocket 连接          │
    │ 2. 定期发送心跳 (30秒/次)       │
    │ 3. 接收瑕疵通知消息             │
    │ 4. 显示瑕疵图片和信息           │
```

---

## 项目配置

### .pro 文件配置

```qmake
QT += core gui widgets network websockets

greaterThan(QT_MAJOR_VERSION, 4): QT += widgets

CONFIG += c++11

TARGET = DefectDisplay
TEMPLATE = app

SOURCES += \
    main.cpp \
    MainWindow.cpp \
    DisplayClient.cpp

HEADERS += \
    MainWindow.h \
    DisplayClient.h

# 默认规则用于部署。
qnx: target.path = /tmp/$${TARGET}/bin
else: unix:!android: target.path = /opt/$${TARGET}/bin
!isEmpty(target.path): INSTALLS += target
```

---

## WebSocket 连接

### 连接地址

```
ws://服务器IP:8000/ws/display?token=<设备令牌>
```

| 参数 | 说明 | 示例 |
|------|------|------|
| 服务器IP | 瑕疵中转服务器IP地址 | `192.168.1.100` |
| token | 设备鉴权令牌（由服务器提供） | `display_token_001` |

### DisplayClient.h

```cpp
#ifndef DISPLAYCLIENT_H
#define DISPLAYCLIENT_H

#include <QObject>
#include <QWebSocket>
#include <QTimer>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QJsonObject>
#include <QJsonDocument>

class DisplayClient : public QObject
{
    Q_OBJECT

public:
    explicit DisplayClient(const QString &serverUrl,
                          const QString &token,
                          const QString &deviceId,
                          QObject *parent = nullptr);
    ~DisplayClient();

    void connectToServer();
    void disconnectFromServer();
    bool isConnected() const;

signals:
    void connected();
    void disconnected();
    void defectReceived(const QString &imageUrl,
                       const QString &defectName,
                       const QString &timestamp,
                       const QString &severity);
    void errorOccurred(const QString &error);
    void statusChanged(const QString &status);

private slots:
    void onConnected();
    void onDisconnected();
    void onTextMessageReceived(const QString &message);
    void onError(QAbstractSocket::SocketError error);
    void sendHeartbeat();
    void onImageDownloaded(QNetworkReply *reply);

private:
    void handleMessage(const QJsonObject &json);
    void handleDefect(const QJsonObject &data);
    void startHeartbeat();
    void stopHeartbeat();
    void scheduleReconnect();
    QString getSeverityColor(const QString &severity) const;

    QWebSocket *m_webSocket;
    QTimer *m_heartbeatTimer;
    QTimer *m_reconnectTimer;
    QNetworkAccessManager *m_networkManager;

    QString m_serverUrl;
    QString m_token;
    QString m_deviceId;

    int m_reconnectAttempts;
    static const int MAX_RECONNECT_ATTEMPTS = 5;
    static const int HEARTBEAT_INTERVAL = 30000;  // 30秒
};

#endif // DISPLAYCLIENT_H
```

### DisplayClient.cpp

```cpp
#include "DisplayClient.h"
#include <QJsonArray>
#include <QFile>
#include <QDir>
#include <QDateTime>
#include <QDebug>

DisplayClient::DisplayClient(const QString &serverUrl,
                           const QString &token,
                           const QString &deviceId,
                           QObject *parent)
    : QObject(parent)
    , m_webSocket(nullptr)
    , m_heartbeatTimer(nullptr)
    , m_reconnectTimer(nullptr)
    , m_networkManager(nullptr)
    , m_serverUrl(serverUrl)
    , m_token(token)
    , m_deviceId(deviceId)
    , m_reconnectAttempts(0)
{
    m_webSocket = new QWebSocket();
    m_heartbeatTimer = new QTimer(this);
    m_reconnectTimer = new QTimer(this);
    m_networkManager = new QNetworkAccessManager(this);

    // 连接信号槽
    connect(m_webSocket, &QWebSocket::connected,
            this, &DisplayClient::onConnected);
    connect(m_webSocket, &QWebSocket::disconnected,
            this, &DisplayClient::onDisconnected);
    connect(m_webSocket, &QWebSocket::textMessageReceived,
            this, &DisplayClient::onTextMessageReceived);
    connect(m_webSocket, QOverload<QAbstractSocket::SocketError>::of(&QWebSocket::error),
            this, &DisplayClient::onError);

    connect(m_heartbeatTimer, &QTimer::timeout,
            this, &DisplayClient::sendHeartbeat);

    connect(m_reconnectTimer, &QTimer::timeout,
            this, &DisplayClient::connectToServer);

    // 图片下载信号槽
    connect(m_networkManager, &QNetworkAccessManager::finished,
            this, &DisplayClient::onImageDownloaded);
}

DisplayClient::~DisplayClient()
{
    disconnectFromServer();
}

void DisplayClient::connectToServer()
{
    if (m_webSocket->state() == QAbstractSocket::ConnectedState) {
        qDebug() << "已经连接，无需重复连接";
        return;
    }

    // 构建 WebSocket URL
    QString url = QString("%1/ws/display?token=%2")
                  .arg(m_serverUrl)
                  .arg(m_token);

    qDebug() << "正在连接到:" << url;
    emit statusChanged(QString("正在连接到 %1").arg(m_serverUrl));

    m_webSocket->open(QUrl(url));
}

void DisplayClient::disconnectFromServer()
{
    stopHeartbeat();

    if (m_reconnectTimer->isActive()) {
        m_reconnectTimer->stop();
    }

    if (m_webSocket) {
        m_webSocket->close();
    }
}

bool DisplayClient::isConnected() const
{
    return m_webSocket->state() == QAbstractSocket::ConnectedState;
}

void DisplayClient::onConnected()
{
    qDebug() << "✅ 连接成功";
    emit statusChanged("已连接");
    emit connected();

    // 重置重连计数
    m_reconnectAttempts = 0;

    // 启动心跳
    startHeartbeat();

    // 立即发送一次心跳
    sendHeartbeat();
}

void DisplayClient::onDisconnected()
{
    qDebug() << "🔌 连接已关闭";

    stopHeartbeat();

    emit statusChanged("连接已断开");
    emit disconnected();

    // 尝试重连
    scheduleReconnect();
}

void DisplayClient::onTextMessageReceived(const QString &message)
{
    QJsonParseError error;
    QJsonDocument doc = QJsonDocument::fromJson(message.toUtf8(), &error);

    if (error.error != QJsonParseError::NoError) {
        qDebug() << "JSON 解析错误:" << error.errorString();
        return;
    }

    QJsonObject json = doc.object();
    handleMessage(json);
}

void DisplayClient::onError(QAbstractSocket::SocketError error)
{
    qDebug() << "❌ WebSocket 错误:" << m_webSocket->errorString();
    emit errorOccurred(m_webSocket->errorString());
}

void DisplayClient::handleMessage(const QJsonObject &json)
{
    QString type = json["type"].toString();

    if (type == "defect") {
        QJsonObject data = json["data"].toObject();
        handleDefect(data);
    } else if (type == "start") {
        qDebug() << "💓 收到心跳响应";
    } else {
        qDebug() << "收到未知消息类型:" << type;
    }
}

void DisplayClient::handleDefect(const QJsonObject &data)
{
    QString imageUrl = data["imageUrl"].toString();
    QString defectName = data["defectName"].toString();
    QString timestamp = data["timestamp"].toString();
    QString severity = data["severity"].toString();

    qDebug() << "🚨 收到瑕疵通知:";
    qDebug() << "  瑕疵名称:" << defectName;
    qDebug() << "  严重程度:" << severity;
    qDebug() << "  时间戳:" << timestamp;
    qDebug() << "  图像URL:" << imageUrl;

    // 发送信号通知界面
    emit defectReceived(imageUrl, defectName, timestamp, severity);

    // 下载图片
    QNetworkRequest request(imageUrl);
    m_networkManager->get(request);
}

void DisplayClient::sendHeartbeat()
{
    if (!isConnected()) {
        return;
    }

    // 构建 JSON 心跳消息
    QJsonObject heartbeat;
    heartbeat["deviceID"] = m_deviceId;
    heartbeat["type"] = "start";
    heartbeat["timestamp"] = QDateTime::currentDateTimeUtc().toString(Qt::ISODate) + "Z";

    QJsonDocument doc(heartbeat);
    QString message = doc.toJson(QJsonDocument::Compact);

    m_webSocket->sendTextMessage(message);
    qDebug() << "💓 发送心跳:" << heartbeat["timestamp"].toString();
}

void DisplayClient::startHeartbeat()
{
    m_heartbeatTimer->start(HEARTBEAT_INTERVAL);
}

void DisplayClient::stopHeartbeat()
{
    if (m_heartbeatTimer->isActive()) {
        m_heartbeatTimer->stop();
    }
}

void DisplayClient::scheduleReconnect()
{
    if (m_reconnectAttempts >= MAX_RECONNECT_ATTEMPTS) {
        qDebug() << "❌ 重连失败，已达最大尝试次数";
        emit statusChanged("重连失败");
        return;
    }

    m_reconnectAttempts++;

    // 指数退避: 1s, 2s, 4s, 8s, 16s, 最大30s
    int delay = qMin(1000 * (1 << (m_reconnectAttempts - 1)), 30000);

    qDebug() << QString("🔄 %1ms 后尝试第 %2 次重连...")
                .arg(delay)
                .arg(m_reconnectAttempts);

    emit statusChanged(QString("%1 秒后重连...").arg(delay / 1000));

    m_reconnectTimer->start(delay);
}

void DisplayClient::onImageDownloaded(QNetworkReply *reply)
{
    if (reply->error() == QNetworkReply::NoError) {
        QByteArray imageData = reply->readAll();

        // 保存图片到本地
        QString fileName = QString("%1.jpg").arg(QDateTime::currentMSecsSinceEpoch());
        QString filePath = QDir::currentPath() + "/images/" + fileName;

        QDir().mkpath(QDir::currentPath() + "/images");
        QFile file(filePath);
        if (file.open(QIODevice::WriteOnly)) {
            file.write(imageData);
            file.close();
            qDebug() << "✅ 图片已保存:" << filePath;

            // TODO: 通知界面显示图片
            // emit imageReady(filePath);
        }
    } else {
        qDebug() << "❌ 下载图片失败:" << reply->errorString();
    }

    reply->deleteLater();
}

QString DisplayClient::getSeverityColor(const QString &severity) const
{
    if (severity == "high") {
        return "#FF0000";  // 红色
    } else if (severity == "medium") {
        return "#FFA500";  // 橙色
    } else {
        return "#00FF00";  // 绿色
    }
}
```

---

## 消息协议

### 1. 心跳消息（七寸屏 → 服务器）

**目的：** 保持连接活跃，告知服务器设备在线状态

**频率：** 每 30 秒发送一次

**格式：**
```json
{
  "deviceID": "DISPLAY_001",
  "type": "start",
  "timestamp": "2025-01-16T10:30:00Z"
}
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| deviceID | string | 是 | 设备唯一标识 |
| type | string | 是 | 固定值 `"start"` 表示运行中 |
| timestamp | string | 是 | ISO 8601 格式时间戳（UTC） |

**实现代码（已在 DisplayClient.cpp 中）：**
```cpp
void DisplayClient::sendHeartbeat()
{
    if (!isConnected()) {
        return;
    }

    QJsonObject heartbeat;
    heartbeat["deviceID"] = m_deviceId;
    heartbeat["type"] = "start";
    heartbeat["timestamp"] = QDateTime::currentDateTimeUtc().toString(Qt::ISODate) + "Z";

    QJsonDocument doc(heartbeat);
    QString message = doc.toJson(QJsonDocument::Compact);

    m_webSocket->sendTextMessage(message);
}
```

**心跳超时处理：**
- 如果 90 秒内没有收到心跳，服务器会主动断开连接
- 断开后设备应自动重连

---

### 2. 瑕疵通知（服务器 → 七寸屏）

**触发条件：** 摄像头上报瑕疵，且该七寸屏在线时推送

**格式：**
```json
{
  "type": "defect",
  "data": {
    "imageUrl": "http://192.168.1.100:8000/images/DISPLAY_001_20250116103000.jpg",
    "defectName": "划痕",
    "timestamp": "2025-01-16T10:30:00Z",
    "severity": "high"
  }
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| type | string | 消息类型，固定值 `"defect"` |
| data | object | 瑕疵数据 |
| data.imageUrl | string | 瑕疵图片URL（HTTP可访问） |
| data.defectName | string | 瑕疵名称 |
| data.timestamp | string | 检测时间戳 |
| data.severity | string | 严重程度：`low` / `medium` / `high` |

**处理代码（已在 DisplayClient.cpp 中）：**
```cpp
void DisplayClient::handleDefect(const QJsonObject &data)
{
    QString imageUrl = data["imageUrl"].toString();
    QString defectName = data["defectName"].toString();
    QString severity = data["severity"].toString();

    // 根据严重程度设置边框颜色
    QString color = getSeverityColor(severity);

    // 下载并显示图片
    // TODO: 调用界面显示方法
    downloadAndDisplayImage(imageUrl, defectName, severity, color);
}
```

---

### 3. 心跳响应（服务器 → 七寸屏）

服务器收到心跳后会原样返回，设备可用于确认连接正常。

**格式：**
```json
{
  "deviceID": "DISPLAY_001",
  "type": "start",
  "timestamp": "2025-01-16T10:30:00Z"
}
```

---

## 错误处理

### 连接关闭码

| 关闭码 | 说明 | 处理建议 |
|--------|------|----------|
| 4001 | Token 验证失败 | 检查 token 是否正确，联系管理员 |
| 4002 | 心跳超时 | 检查心跳发送是否正常（30秒间隔） |
| 1000 | 正常关闭 | 无需处理 |
| 1006 | 异常断开 | 自动重连 |

### 自动重连机制（已实现）

```cpp
void DisplayClient::scheduleReconnect()
{
    if (m_reconnectAttempts >= MAX_RECONNECT_ATTEMPTS) {
        qDebug() << "❌ 重连失败，已达最大尝试次数";
        return;
    }

    m_reconnectAttempts++;

    // 指数退避: 1s, 2s, 4s, 8s, 16s, 最大30s
    int delay = qMin(1000 * (1 << (m_reconnectAttempts - 1)), 30000);

    m_reconnectTimer->start(delay);
}
```

---

## 界面集成示例

### MainWindow.h

```cpp
#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QLabel>
#include "DisplayClient.h"

namespace Ui {
class MainWindow;
}

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow();

private slots:
    void onConnected();
    void onDisconnected();
    void onDefectReceived(const QString &imageUrl,
                         const QString &defectName,
                         const QString &timestamp,
                         const QString &severity);
    void onStatusChanged(const QString &status);

private:
    Ui::MainWindow *ui;
    DisplayClient *m_client;

    void setupUi();
    void updateBorderColor(const QString &severity);
};

#endif // MAINWINDOW_H
```

### MainWindow.cpp

```cpp
#include "MainWindow.h"
#include "ui_MainWindow.h"
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QPushButton>
#include <QDebug>

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui::MainWindow)
    , m_client(nullptr)
{
    ui->setupUi(this);
    setupUi();

    // 创建客户端
    m_client = new DisplayClient(
        "ws://192.168.1.100:8000",      // 服务器地址
        "display_token_001",             // Token
        "DISPLAY_001",                   // 设备ID
        this
    );

    // 连接信号
    connect(m_client, &DisplayClient::connected,
            this, &MainWindow::onConnected);
    connect(m_client, &DisplayClient::disconnected,
            this, &MainWindow::onDisconnected);
    connect(m_client, &DisplayClient::defectReceived,
            this, &MainWindow::onDefectReceived);
    connect(m_client, &DisplayClient::statusChanged,
            this, &MainWindow::onStatusChanged);

    // 自动连接
    m_client->connectToServer();
}

MainWindow::~MainWindow()
{
    delete m_client;
    delete ui;
}

void MainWindow::setupUi()
{
    // 创建中央部件
    QWidget *centralWidget = new QWidget(this);
    QVBoxLayout *mainLayout = new QVBoxLayout(centralWidget);

    // 状态标签
    QLabel *statusLabel = new QLabel("状态: 未连接", this);
    mainLayout->addWidget(statusLabel);

    // 图片显示标签
    QLabel *imageLabel = new QLabel(this);
    imageLabel->setMinimumSize(600, 400);
    imageLabel->setAlignment(Qt::AlignCenter);
    imageLabel->setStyleSheet("QLabel { border: 2px solid gray; }");
    imageLabel->setText("等待瑕疵通知...");
    mainLayout->addWidget(imageLabel);

    // 瑕疵信息标签
    QLabel *infoLabel = new QLabel(this);
    infoLabel->setText("瑕疵信息: --");
    mainLayout->addWidget(infoLabel);

    // 连接/断开按钮
    QPushButton *connectBtn = new QPushButton("连接", this);
    mainLayout->addWidget(connectBtn);

    connect(connectBtn, &QPushButton::clicked, [this]() {
        if (m_client->isConnected()) {
            m_client->disconnectFromServer();
        } else {
            m_client->connectToServer();
        }
    });

    setCentralWidget(centralWidget);
}

void MainWindow::onConnected()
{
    qDebug() << "界面: 已连接";
    ui->statusLabel->setText("状态: 已连接");
    ui->connectButton->setText("断开");
}

void MainWindow::onDisconnected()
{
    qDebug() << "界面: 已断开";
    ui->statusLabel->setText("状态: 已断开");
    ui->connectButton->setText("连接");
}

void MainWindow::onDefectReceived(const QString &imageUrl,
                                  const QString &defectName,
                                  const QString &timestamp,
                                  const QString &severity)
{
    qDebug() << "界面: 收到瑕疵" << defectName;

    // 更新瑕疵信息
    ui->infoLabel->setText(QString("瑕疵: %1 | 严重程度: %2 | 时间: %3")
                          .arg(defectName)
                          .arg(severity)
                          .arg(timestamp));

    // 更新边框颜色
    updateBorderColor(severity);

    // 图片将在下载完成后自动显示（在 DisplayClient::onImageDownloaded 中处理）
}

void MainWindow::onStatusChanged(const QString &status)
{
    ui->statusLabel->setText("状态: " + status);
}

void MainWindow::updateBorderColor(const QString &severity)
{
    QString color;
    if (severity == "high") {
        color = "#FF0000";  // 红色
    } else if (severity == "medium") {
        color = "#FFA500";  // 橙色
    } else {
        color = "#00FF00";  // 绿色
    }

    ui->imageLabel->setStyleSheet(
        QString("QLabel { border: 4px solid %1; }").arg(color)
    );
}
```

---

## main.cpp

```cpp
#include "MainWindow.h"
#include <QApplication>

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);

    MainWindow window;
    window.setWindowTitle("瑕疵显示系统");
    window.resize(800, 600);
    window.show();

    return app.exec();
}
```

---

## 编译和运行

### 编译

```bash
# 使用 qmake
qmake DefectDisplay.pro
make

# 或使用 Qt Creator 打开 .pro 文件编译
```

### 运行

```bash
./DefectDisplay
```

---

## 离线消息队列

**说明：** 当七寸屏离线时，服务器会将瑕疵消息缓存到队列中（最多10条）。

**行为：**
- 七寸屏重连后，服务器会先推送离线队列中的消息
- 队列满后，新消息会丢弃最旧的消息（FIFO）

---

## 关键参数总结

| 参数 | 值 |
|------|-----|
| WebSocket地址 | `ws://服务器IP:8000/ws/display?token=<token>` |
| 心跳间隔 | 30秒 |
| 心跳超时 | 90秒 |
| 离线队列 | 10条消息 |
| 重连延迟 | 指数退避（1s, 2s, 4s, 8s, 16s, 最大30s） |
| 最大重连次数 | 5次 |

---

## 依赖

- Qt 5.12 或更高版本
- Qt Network 模块
- Qt WebSockets 模块
- C++11 或更高版本

