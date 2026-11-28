# 실무 오류 대처(Error Handling) 베스트 프랙티스
# 네트워크 순단이나 API 할당량 초과 시 프로그램이 비정상 종료되는 것을 방지하기 위해 예외 처리를 반드시 포함해야 합니다.

import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def safe_generate(prompt: str, retries: int = 3) -> str:
    for attempt in range(1, retries + 1):
        try:
            res = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=prompt
            )
            return res.text
        except APIError as e:
            print(f"⚠️ API 호출 오류 발생 (시도 {attempt}/{retries}): {e.message}")
            if attempt == retries:
                raise e
            time.sleep(2 ** attempt)  # 지수 백오프(Exponential Backoff) 대기

if __name__ == "__main__":
    result = safe_generate("API 안정성 테스트 완료.")
    print("결과:", result)
