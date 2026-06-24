#include <SoftwareSerial.h>
#include <avr/interrupt.h>

// DC motor + encoder
#define ENC_A   3
#define ENC_B   2
#define DC_IN3  5
#define DC_IN4  7
#define DC_ENB  10

// TF Mini (SoftwareSerial)
#define TFMINI_RX 9
#define TFMINI_TX 4

// Stepper motor 
#define STP_IN1 8
#define STP_IN2 11
#define STP_IN3 12
#define STP_IN4 13

SoftwareSerial tfSerial(TFMINI_RX, TFMINI_TX);


volatile long encoderCount = 0;
volatile uint8_t encPrev = 0;

// ================================================================
// Scan parameters
// ================================================================
const long  STEPPER_REV        = 2048L;   
const long  TILT_STEP_STEPS    = 10L;     
const long  TILT_MAX_STEPS     = 340L;    
const long  TILT_START_STEPS   = 0L;    
const float STEPPER_DEG_PER_STEP = 360.0f / STEPPER_REV;
const int   STEPPER_RPM   = 4; 

// ================================================================
// DC motor / encoder specs
// ================================================================
const float COUNTS_PER_REV = 1320.0f;
const float DEG_PER_COUNT  = 360.0f / COUNTS_PER_REV;

// ================================================================
// LiDAR fixed-delay compensation
// ================================================================
const unsigned long HISTORY_SAMPLE_US = 1000UL;
const uint8_t HISTORY_SIZE = 96;
const unsigned long LIDAR_DELAY_US = 1000UL;

unsigned long encoderHistoryUs[HISTORY_SIZE];
long encoderHistoryCount[HISTORY_SIZE];
uint8_t encoderHistoryHead = 0;
uint8_t encoderHistorySamples = 0;
unsigned long lastHistorySampleUs = 0;

// ================================================================
// PID gains (turntable)
// ================================================================
float Kp = 0.80f;
float Ki = 0.05f;
float Kd = 0.32f;

// ---- PID state ----
long targetCount = 0;
float integral = 0.0f;
long prevError = 0;
unsigned long prevTime = 0;

// ---- timed move profile state ----
bool profileActive = false;
bool profileGenerating = false;
long profileStartCount = 0;
long profileDeltaCount = 0;
unsigned long profileStartMs = 0;

// ---- control limits ----
const int   PWM_MAX       = 85;  
const int   PWM_MIN_KICK  = 72; 
const long  TOLERANCE     = 25;
const float INTEGRAL_MAX  = 5000;
const unsigned long PROFILE_MOVE_MS = 5500; 
const int   PROFILE_FF_PWM = 64;

// ================================================================
// TF Mini state
// ================================================================
int tfDistance = 0;
int tfStrength = 0;
bool tfValid = false;
unsigned long tfLastUpdate = 0;
long tfEncoderCount = 0;
bool tfSampleReady = false;

uint8_t tfBuf[9];
uint8_t tfIdx = 0;

// ================================================================
// Scanner state machine
// ================================================================
enum ScanState {
  IDLE,
  PAN_SCANNING  
};


ScanState state = IDLE;
long currentTiltSteps = TILT_START_STEPS;  
long totalStepsDone = 0;                   

#define STEPPER_MASK 0x39  

const uint8_t stepperPattern[] = {
  0x01,  
  0x08,  
  0x10,  
  0x20   
};

const uint16_t stepperDelayTime = 60000000UL / STEPPER_RPM / STEPPER_REV;

uint8_t stepperIndex = 0;
bool stepperInit = false;

float currentTiltDeg() {
  return currentTiltSteps * STEPPER_DEG_PER_STEP;
}

float panDegFromCount(long count) {
  long countsPerRev = (long)COUNTS_PER_REV;
  long wrappedCount = count % countsPerRev;
  if (wrappedCount < 0) wrappedCount += countsPerRev;
  return wrappedCount * DEG_PER_COUNT;
}

void flushTfmini() {
  while (tfSerial.available()) tfSerial.read();
  tfIdx = 0;
  tfValid = false;
  tfLastUpdate = 0;
  tfEncoderCount = 0;
  tfSampleReady = false;
}

uint8_t encoderPinsNow() {
  uint8_t pins = PIND;
  uint8_t encNow = 0;
  if (pins & (1 << PD3)) encNow |= 0x01; 
  if (pins & (1 << PD2)) encNow |= 0x02;  
  return encNow;
}

void updateEncoderFromPins() {
  uint8_t encNow = encoderPinsNow();
  uint8_t transition = (encPrev << 2) | encNow;

  if (transition == 0b0001 ||
      transition == 0b0111 ||
      transition == 0b1110 ||
      transition == 0b1000) {
    encoderCount++;
  } else if (transition == 0b0010 ||
             transition == 0b1011 ||
             transition == 0b1101 ||
             transition == 0b0100) {
    encoderCount--;
  }

  encPrev = encNow;
}

long encoderRead() {
  uint8_t oldSREG = SREG;
  cli();
  long value = encoderCount;
  SREG = oldSREG;
  return value;
}

void encoderWrite(long value) {
  uint8_t oldSREG = SREG;
  cli();
  encoderCount = value;
  encPrev = encoderPinsNow();
  EIFR = (1 << INTF0) | (1 << INTF1);
  SREG = oldSREG;
}

void setupEncoder() {
  EIMSK &= ~((1 << INT0) | (1 << INT1));

  DDRD &= ~((1 << PD2) | (1 << PD3));
  PORTD |= (1 << PD2) | (1 << PD3);
  delayMicroseconds(2000);

  encoderCount = 0;
  encPrev = encoderPinsNow();

  EICRA = (EICRA & ~((1 << ISC01) | (1 << ISC00) | (1 << ISC11) | (1 << ISC10))) |
          (1 << ISC00) | (1 << ISC10);
  EIFR = (1 << INTF0) | (1 << INTF1);
  EIMSK |= (1 << INT0) | (1 << INT1);
}

ISR(INT0_vect) {
  updateEncoderFromPins();
}

ISR(INT1_vect) {
  updateEncoderFromPins();
}

bool timeAfterOrEqual(unsigned long a, unsigned long b) {
  return (long)(a - b) >= 0;
}

void pushEncoderHistory(unsigned long sampleUs, long sampleCount) {
  encoderHistoryUs[encoderHistoryHead] = sampleUs;
  encoderHistoryCount[encoderHistoryHead] = sampleCount;
  encoderHistoryHead = (encoderHistoryHead + 1) % HISTORY_SIZE;
  if (encoderHistorySamples < HISTORY_SIZE) encoderHistorySamples++;
  lastHistorySampleUs = sampleUs;
}

void resetEncoderHistory() {
  encoderHistoryHead = 0;
  encoderHistorySamples = 0;
  pushEncoderHistory(micros(), encoderRead());
}

void updateEncoderHistory() {
  unsigned long nowUs = micros();
  if (encoderHistorySamples == 0 ||
      (unsigned long)(nowUs - lastHistorySampleUs) >= HISTORY_SAMPLE_US) {
    pushEncoderHistory(nowUs, encoderRead());
  }
}

bool encoderCountAtTime(unsigned long targetUs, long *countOut) {
  if (encoderHistorySamples == 0) return false;

  uint8_t oldestIndex = (encoderHistoryHead + HISTORY_SIZE - encoderHistorySamples) % HISTORY_SIZE;
  uint8_t newestIndex = (encoderHistoryHead + HISTORY_SIZE - 1) % HISTORY_SIZE;
  unsigned long oldestUs = encoderHistoryUs[oldestIndex];
  unsigned long newestUs = encoderHistoryUs[newestIndex];

  if (!timeAfterOrEqual(targetUs, oldestUs)) {
    return false;
  }

  if (timeAfterOrEqual(targetUs, newestUs)) {
    *countOut = encoderHistoryCount[newestIndex];
    return true;
  }

  uint8_t beforeIndex = oldestIndex;
  for (uint8_t i = 1; i < encoderHistorySamples; i++) {
    uint8_t afterIndex = (oldestIndex + i) % HISTORY_SIZE;
    if (timeAfterOrEqual(encoderHistoryUs[afterIndex], targetUs)) {
      unsigned long beforeUs = encoderHistoryUs[beforeIndex];
      unsigned long afterUs = encoderHistoryUs[afterIndex];
      long beforeCount = encoderHistoryCount[beforeIndex];
      long afterCount = encoderHistoryCount[afterIndex];
      unsigned long spanUs = afterUs - beforeUs;

      if (spanUs == 0) {
        *countOut = afterCount;
      } else {
        float ratio = (targetUs - beforeUs) / (float)spanUs;
        float interpolated = beforeCount + (afterCount - beforeCount) * ratio;
        *countOut = (long)(interpolated + (interpolated >= 0.0f ? 0.5f : -0.5f));
      }
      return true;
    }
    beforeIndex = afterIndex;
  }

  *countOut = encoderHistoryCount[newestIndex];
  return true;
}

void step_get(long step) {
  if (!stepperInit) {
    DDRB |= STEPPER_MASK;
    PORTB &= ~STEPPER_MASK;
    stepperInit = true;
  }

  int direction = step >= 0 ? 1 : -1;
  long count = step >= 0 ? step : -step;

  for (long i = 0; i < count; i++) {
    if (direction > 0) {
      stepperIndex = (stepperIndex + 1) % 4;
    } else {
      stepperIndex = (stepperIndex + 3) % 4;
    }

    PORTB = (PORTB & ~STEPPER_MASK) | stepperPattern[stepperIndex];
    delayMicroseconds(stepperDelayTime);
  }

  PORTB &= ~STEPPER_MASK;
  delay(500);
}

void setupDcMotor() {
  DDRD |= (1 << PD5) | (1 << PD7);  
  PORTD &= ~((1 << PD5) | (1 << PD7));

  DDRB |= (1 << PB2); 

  OCR1B = 0;
  TCCR1A = (1 << COM1B1) | (1 << WGM10);
  TCCR1B = (1 << WGM12) | (1 << CS11) | (1 << CS10);
}

void driveMotor(int pwm) {
  if (pwm > 0) {
    PORTD = (PORTD & ~(1 << PD5)) | (1 << PD7);
  } else if (pwm < 0) {
    PORTD = (PORTD | (1 << PD5)) & ~(1 << PD7);
    pwm = -pwm;
  } else {
    PORTD &= ~((1 << PD5) | (1 << PD7));
  }

  if (pwm > PWM_MAX) pwm = PWM_MAX;
  OCR1B = pwm;
}

void moveByDegrees(float deltaDeg) {
  long currentCount = encoderRead();
  profileActive = false;
  profileGenerating = false;
  targetCount = currentCount + (long)(deltaDeg * COUNTS_PER_REV / 360.0f);
  integral = 0.0f;
  prevError = targetCount - currentCount;
  prevTime = millis();
}

void startTimedMoveDegrees(float deltaDeg) {
  long currentCount = encoderRead();
  long deltaCount = (long)(deltaDeg * COUNTS_PER_REV / 360.0f);

  profileStartCount = currentCount;
  profileDeltaCount = deltaCount;
  profileStartMs = millis();
  profileActive = true;
  profileGenerating = true;

  targetCount = currentCount;
  integral = 0.0f;
  prevError = 0;
  prevTime = millis();
}

bool readTfmini() {
  while (tfSerial.available()) {
    uint8_t b = tfSerial.read();
    if (tfIdx == 0) {
      if (b == 0x59) tfBuf[tfIdx++] = b;
    } else if (tfIdx == 1) {
      if (b == 0x59) tfBuf[tfIdx++] = b;
      else tfIdx = 0;
    } else {
      tfBuf[tfIdx++] = b;
      if (tfIdx == 9) {
        tfIdx = 0;
        uint16_t sum = 0;
        for (int i = 0; i < 8; i++) sum += tfBuf[i];
        if ((sum & 0xFF) == tfBuf[8]) {
          unsigned long sampleMs = millis();
          unsigned long sampleUs = micros();
          long sampleCount = encoderRead();
          long compensatedCount = sampleCount;

          if (LIDAR_DELAY_US > 0) {
            unsigned long targetUs = sampleUs - LIDAR_DELAY_US;
            if (!encoderCountAtTime(targetUs, &compensatedCount)) {
              return false;
            }
          }

          tfDistance = (uint16_t)tfBuf[2] | ((uint16_t)tfBuf[3] << 8);
          tfStrength = (uint16_t)tfBuf[4] | ((uint16_t)tfBuf[5] << 8);
          tfValid = true;
          tfLastUpdate = sampleMs;
          tfEncoderCount = compensatedCount;
          tfSampleReady = true;
          return true;
        }
      }
    }
  }

  return false;
}

void setup() {
  Serial.begin(115200);
  tfSerial.begin(115200);

  setupDcMotor();

  pinMode(STP_IN1, OUTPUT);
  pinMode(STP_IN2, OUTPUT);
  pinMode(STP_IN3, OUTPUT);
  pinMode(STP_IN4, OUTPUT);
  setupEncoder();
  resetEncoderHistory();
  prevTime = millis();

  Serial.println(F("# READY"));
}

void loop() {
  updateEncoderHistory();
  readTfmini();

  // ---------------------------------------------------------------
  // Handle PC commands
  //   'S'    = start full 3D scan sequence
  //   'H'    = halt everything and return stepper home
  // ---------------------------------------------------------------
  if (Serial.available()) {
    char peek = Serial.peek();

    if (peek == 'S' || peek == 's') {
      Serial.read();
      currentTiltSteps = TILT_START_STEPS;
      totalStepsDone = 0;
      encoderWrite(0);
      resetEncoderHistory();
      flushTfmini();
      Serial.println(F("# SCAN_3D_START"));
      Serial.print(F("# TILT ")); Serial.println(currentTiltDeg(), 2);
      startTimedMoveDegrees(360.0f);
      state = PAN_SCANNING;
    } else if (peek == 'H' || peek == 'h') {
      Serial.read();
      driveMotor(0);
      targetCount = encoderRead();
      profileActive = false;
      profileGenerating = false;
      step_get(totalStepsDone);
      totalStepsDone = 0;
      currentTiltSteps = TILT_START_STEPS;
      flushTfmini();
      resetEncoderHistory();
      Serial.println(F("# SCAN_HALT"));
      state = IDLE;
    } else {
      float deg = Serial.parseFloat();
      while (Serial.available()) Serial.read();
      if (deg != 0.0f) moveByDegrees(deg);
    }
  }

  // ---------------------------------------------------------------
  // CSV stream on each LiDAR frame: tilt_deg, pan_deg, distance_cm, strength
  // ---------------------------------------------------------------
  if (state == PAN_SCANNING && tfSampleReady) {
    long countAtLidar = tfEncoderCount;
    float panDeg = panDegFromCount(countAtLidar);

    Serial.print(currentTiltDeg(), 2); Serial.print(',');
    Serial.print(panDeg, 2);     Serial.print(',');
    Serial.print(tfDistance);    Serial.print(',');
    Serial.println(tfStrength);
    tfSampleReady = false;
  }

  // ---------------------------------------------------------------
  // PID loop for turntable 
  // ---------------------------------------------------------------
  unsigned long now = millis();
  float dt = (now - prevTime) / 1000.0f;
  if (dt < 0.005f) return; 
  prevTime = now;

  if (profileActive) {
    unsigned long profileElapsed = now - profileStartMs;
    if (profileElapsed >= PROFILE_MOVE_MS) {
      targetCount = profileStartCount + profileDeltaCount;
      profileGenerating = false;
    } else {
      float progress = profileElapsed / (float)PROFILE_MOVE_MS;
      targetCount = profileStartCount + (long)(profileDeltaCount * progress);
      profileGenerating = true;
    }
  }

  long currentCount = encoderRead();
  long error = targetCount - currentCount;

  if (state == PAN_SCANNING) {
    if (abs(error) <= TOLERANCE && (!profileActive || !profileGenerating)) {
      driveMotor(0);
      profileActive = false;
      profileGenerating = false;

      integral = 0;
      prevError = error;

      if (state == PAN_SCANNING) {
        Serial.println(F("# SLICE_END"));

        if (currentTiltSteps + TILT_STEP_STEPS <= TILT_MAX_STEPS) {
          delay(700);
          step_get(-TILT_STEP_STEPS);
          currentTiltSteps += TILT_STEP_STEPS;
          totalStepsDone += TILT_STEP_STEPS;
          Serial.print(F("# TILT ")); Serial.println(currentTiltDeg(), 2);
          flushTfmini();
          resetEncoderHistory();
          startTimedMoveDegrees(360.0f);
          state = PAN_SCANNING;
        } else {
          Serial.println(F("# SCAN_3D_END"));
          step_get(totalStepsDone);
          totalStepsDone = 0;
          currentTiltSteps = TILT_START_STEPS;
          flushTfmini();
          resetEncoderHistory();
          Serial.println(F("# HOME"));
          state = IDLE;
        }
      }
    } else {
      integral += error * dt;
      if (integral > INTEGRAL_MAX) integral = INTEGRAL_MAX;
      if (integral < -INTEGRAL_MAX) integral = -INTEGRAL_MAX;

      float derivative = (error - prevError) / dt;
      prevError = error;

      float output = Kp * error + Ki * integral + Kd * derivative;
      if (profileActive && profileGenerating && PROFILE_FF_PWM > 0 && profileDeltaCount != 0) {
        output += profileDeltaCount > 0 ? PROFILE_FF_PWM : -PROFILE_FF_PWM;
      }

      if (output > PWM_MAX) output = PWM_MAX;
      if (output < -PWM_MAX) output = -PWM_MAX;

      int pwm = (int)output;
      if (pwm > 0 && pwm < PWM_MIN_KICK) pwm = PWM_MIN_KICK;
      if (pwm < 0 && pwm > -PWM_MIN_KICK) pwm = -PWM_MIN_KICK;
      driveMotor(pwm);
    }
  }

}
