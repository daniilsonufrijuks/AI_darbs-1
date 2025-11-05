"""
Text Processing and Question Generation System
Uses Hugging Face for text summarization and OpenAI for keyword extraction and question generation.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import os
from huggingface_hub import InferenceClient
from openai import OpenAI
import logging

# configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Try to load a local .env file if python-dotenv is installed. This is optional
# but convenient for local development. If python-dotenv isn't installed, the
# script will continue and rely on real environment variables.
try:
    from dotenv import load_dotenv
    load_dotenv()
    logger.info('Loaded environment variables from .env (if present)')
except Exception:
    logger.debug('python-dotenv not available — skipping .env loading')


class TextProcessor(ABC):
    """Abstract base class for text processing operations."""
    
    @abstractmethod
    def process(self, text: str, **kwargs) -> Any:
        pass


class TextSummarizer(TextProcessor):
    """Handles text summarization using Hugging Face models."""
    
    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        hf_token = os.getenv('HF_TOKEN')
        if not hf_token:
            raise ValueError("HF_TOKEN environment variable is not set")
        
        self.client = InferenceClient(token=hf_token)
        self.model_name = model_name
        logger.info(f"Initialized TextSummarizer with model: {model_name}")
    
    def process(self, text: str, max_length: int = 150, min_length: int = 30) -> str:
        """
        Summarize the input text.
        
        Args:
            text: Input text to summarize
            max_length: Maximum length of summary
            min_length: Minimum length of summary
            
        Returns:
            Summarized text
        """
        try:
            if len(text.strip()) < 50:
                logger.warning("Input text is very short, returning original text")
                return text
            
            # Hugging Face summarization
            summary = self.client.summarization(
                text,
                model=self.model_name,
                parameters={
                    "max_length": max_length,
                    "min_length": min_length,
                    "do_sample": False
                }
            )
            
            return summary
            
        except Exception as e:
            logger.error(f"Error in text summarization: {e}")
            # Fallback: return first few sentences
            sentences = text.split('.')
            return '. '.join(sentences[:3]) + '.'


class KeywordExtractor(TextProcessor):
    """Extracts descriptive keywords from text using OpenAI."""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        openai_api_key = os.getenv('OPENAI_API_KEY')
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")
        
        self.client = OpenAI(api_key=openai_api_key)
        self.model_name = model_name
        logger.info(f"Initialized KeywordExtractor with model: {model_name}")
    
    def process(self, text: str, num_keywords: int = 5) -> List[str]:
        """
        Extract keywords from text using OpenAI.
        
        Args:
            text: Input text to analyze
            num_keywords: Number of keywords to extract
            
        Returns:
            List of extracted keywords
        """
        try:
            prompt = self._create_keyword_prompt(text, num_keywords)
            
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that extracts keywords from text."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=100,
                temperature=0.3
            )
            
            keywords_text = response.choices[0].message.content.strip()
            keywords = self._parse_keywords_response(keywords_text, num_keywords)
            return keywords
            
        except Exception as e:
            logger.error(f"Error in keyword extraction with OpenAI: {e}")
            # Fallback: extract simple words
            words = [word.strip('.,!?()[]{}":;') for word in text.split() if len(word) > 5]
            return list(set(words))[:num_keywords]
    
    def _create_keyword_prompt(self, text: str, num_keywords: int) -> str:
        """Create prompt for keyword extraction."""
        return f"""
        Extract exactly {num_keywords} most important and descriptive keywords from the following text.
        Return only the keywords as a comma-separated list, without any additional text or numbering.
        
        Text: {text[:800]}
        
        Keywords:
        """
    
    def _parse_keywords_response(self, response: str, expected_count: int) -> List[str]:
        """Parse and clean the keywords from OpenAI response."""
        # Clean response and split by commas
        keywords = [kw.strip() for kw in response.split(',')]
        
        # Remove empty strings and limit to expected count
        keywords = [kw for kw in keywords if kw and len(kw) > 2][:expected_count]
        
        # If we got fewer keywords than expected, add generic ones
        while len(keywords) < expected_count:
            keywords.append(f"concept_{len(keywords) + 1}")
        
        return keywords


class QuestionGenerator(TextProcessor):
    """Generates multiple-choice questions from text using OpenAI."""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        # initialize OpenAI
        openai_api_key = os.getenv('OPENAI_API_KEY')
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")
        
        self.client = OpenAI(api_key=openai_api_key)
        self.model_name = model_name
        logger.info(f"Initialized QuestionGenerator with model: {model_name}")
    
    def process(self, text: str, num_questions: int = 3) -> List[Dict[str, Any]]:
        """
        Generate multiple-choice questions from text using OpenAI.
        
        Args:
            text: Input text for question generation
            num_questions: Number of questions to generate
            
        Returns:
            List of question dictionaries with question, options, and answer
        """
        try:
            prompt = self._create_question_prompt(text, num_questions)
            
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that creates educational multiple-choice questions."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=800,
                temperature=0.7
            )
            
            questions_text = response.choices[0].message.content.strip()
            questions = self._parse_questions_response(questions_text, num_questions)
            return questions
            
        except Exception as e:
            logger.error(f"Error in question generation with OpenAI: {e}")
            return self._generate_fallback_questions(text, num_questions)
    
    def _create_question_prompt(self, text: str, num_questions: int) -> str:
        """Create prompt for question generation."""
        return f"""
        Based on the following text, generate {num_questions} high-quality multiple-choice questions with 4 options each (A, B, C, D).
        For each question, indicate the correct answer.
        
        IMPORTANT: Format each question EXACTLY like this:
        Q: [question text]
        A) [option A]
        B) [option B]
        C) [option C]
        D) [option D]
        Answer: [correct letter]
        
        Make sure the questions test comprehension of the text and the options are plausible but only one is correct.
        
        Text: {text[:1500]}
        
        Questions:
        """
    
    def _parse_questions_response(self, response: str, expected_count: int) -> List[Dict[str, Any]]:
        """Parse and structure questions from OpenAI response."""
        questions = []
        lines = [line.strip() for line in response.split('\n') if line.strip()]
        
        i = 0
        while i < len(lines) and len(questions) < expected_count:
            line = lines[i]
            
            if line.startswith('Q:'):
                question_text = line[2:].strip()
                options = {}
                correct_answer = None
                
                j = i + 1
                options_found = 0
                
                while j < len(lines) and options_found < 4:
                    option_line = lines[j]
                    
                    if option_line.startswith(('A)', 'B)', 'C)', 'D)')):
                        option_key = option_line[0]
                        option_text = option_line[2:].strip()
                        options[option_key] = option_text
                        options_found += 1
                    j += 1
                
                # llook for answer
                while j < len(lines) and j < i + 10:
                    answer_line = lines[j]
                    if answer_line.startswith('Answer:'):
                        correct_answer = answer_line[7:].strip()
                        break
                    j += 1
                
                if question_text and len(options) == 4 and correct_answer:
                    questions.append({
                        'question': question_text,
                        'options': options,
                        'correct_answer': correct_answer
                    })
                
                i = j 
            else:
                i += 1
        
        return questions
    
    def _generate_fallback_questions(self, text: str, num_questions: int) -> List[Dict[str, Any]]:
        """Generate simple fallback questions if OpenAI fails."""
        sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 10]
        questions = []
        
        for i in range(min(num_questions, len(sentences))):
            sentence = sentences[i]
            words = sentence.split()
            if len(words) > 5:
                questions.append({
                    'question': f"What is the main topic of: '{sentence[:100]}...'?",
                    'options': {
                        'A': 'Technology',
                        'B': 'Science', 
                        'C': 'Literature',
                        'D': 'History'
                    },
                    'correct_answer': 'A'
                })
        
        return questions


class TextProcessingService:
    """Main service class that orchestrates text processing operations."""
    
    def __init__(self):
        # Initialize all processors
        try:
            self.summarizer = TextSummarizer()
            self.keyword_extractor = KeywordExtractor()
            self.question_generator = QuestionGenerator()
            logger.info("TextProcessingService initialized with Hugging Face (summarization) and OpenAI (keywords & questions)")
        except ValueError as e:
            logger.error(f"Failed to initialize TextProcessingService: {e}")
            raise
    
    def process_text_file(self, file_path: str, num_keywords: int = 5, num_questions: int = 3) -> Dict[str, Any]:
        """
        Process text file and generate summary, keywords, and questions.
        
        Args:
            file_path: Path to the text file
            num_keywords: Number of keywords to extract
            num_questions: Number of questions to generate
            
        Returns:
            Dictionary containing processing results
        """
        try:
            # Read text from file
            text = self._read_text_file(file_path)
            
            if not text:
                raise ValueError("File is empty or could not be read")
            
            logger.info(f"Processing text file: {file_path} (length: {len(text)} characters)")
            
            # Perform all processing operations
            summary = self.summarizer.process(text)
            keywords = self.keyword_extractor.process(text, num_keywords)
            questions = self.question_generator.process(text, num_questions)
            
            return {
                'original_text_length': len(text),
                'summary': summary,
                'keywords': keywords,
                'questions': questions,
                'processing_success': True
            }
            
        except Exception as e:
            logger.error(f"Error processing text file: {e}")
            return {
                'processing_success': False,
                'error': str(e)
            }
    
    def _read_text_file(self, file_path: str) -> str:
        """Read text content from file with error handling."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {file_path}")
        except UnicodeDecodeError:
            # Try with different encoding if UTF-8 fails
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read()


class ResultPresenter:
    """Handles the presentation of processing results."""
    
    @staticmethod
    def display_results(results: Dict[str, Any]) -> None:
        """Display processing results in a user-friendly format."""
        if not results.get('processing_success', False):
            print("Processing failed:", results.get('error', 'Unknown error'))
            return
        
        print("\n" + "="*60)
        print("TEXT PROCESSING RESULTS")
        print("="*60)
        
        print(f"\nOriginal text length: {results['original_text_length']} characters")
        
        print(f"\nSUMMARY (Hugging Face):")
        print(f"{results['summary']}")
        
        print(f"\nKEYWORDS ({len(results['keywords'])} - OpenAI):")
        for i, keyword in enumerate(results['keywords'], 1):
            print(f"  {i}. {keyword}")
        
        print(f"\nQUESTIONS ({len(results['questions'])} - OpenAI):")
        for i, question_data in enumerate(results['questions'], 1):
            print(f"\n  Q{i}: {question_data['question']}")
            for option, text in question_data['options'].items():
                print(f"     {option}) {text}")
            print(f"    Correct answer: {question_data['correct_answer']}")


def check_environment_variables():
    """Check if required environment variables are set."""
    missing_vars = []
    
    if not os.getenv('HF_TOKEN'):
        missing_vars.append('HF_TOKEN')
    
    if not os.getenv('OPENAI_API_KEY'):
        missing_vars.append('OPENAI_API_KEY')
    
    return missing_vars


def main():
    """Main function to run the text processing system."""
    try:
        
        # Initialize service
        service = TextProcessingService()
        
        # file path
        file_path = input("Enter the path to the text file: ").strip()
        
        # Validate file
        if not os.path.exists(file_path):
            print("Error: File does not exist!")
            return
        
        # Get parameters from user
        try:
            num_keywords = int(input("Enter number of keywords to extract (default 5): ") or "5")
            num_questions = int(input("Enter number of questions to generate (default 3): ") or "3")
        except ValueError:
            print("Using default values (5 keywords, 3 questions)")
            num_keywords = 5
            num_questions = 3
        
        # Process the file
        print("\nProcessing text file...")
        print("   Summarization: Hugging Face")
        print("   -> Keywords: OpenAI")
        print("   -> Questions: OpenAI")
        
        results = service.process_text_file(
            file_path, 
            num_keywords=num_keywords, 
            num_questions=num_questions
        )
        
        # Display results
        ResultPresenter.display_results(results)
        
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user")
    except Exception as e:
        print(f"Unexpected error: {e}")
        logger.exception("Unexpected error in main function")


if __name__ == "__main__":
    main()