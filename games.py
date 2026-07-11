import streamlit as st
import random

def tic_tac_toe():
    st.markdown("### ❌⭕ Tic-Tac-Toe")
    
    # Initialize Game State
    if 'board' not in st.session_state:
        st.session_state.board = [''] * 9
        st.session_state.turn = 'X'
        st.session_state.winner = None
        st.session_state.draw = False

    def check_winner():
        board = st.session_state.board
        winning_combos = [
            (0, 1, 2), (3, 4, 5), (6, 7, 8), # Rows
            (0, 3, 6), (1, 4, 7), (2, 5, 8), # Cols
            (0, 4, 8), (2, 4, 6)             # Diagonals
        ]
        for a, b, c in winning_combos:
            if board[a] == board[b] == board[c] and board[a] != '':
                st.session_state.winner = board[a]
                return
        if '' not in board:
            st.session_state.draw = True

    def handle_click(i):
        if st.session_state.board[i] == '' and not st.session_state.winner:
            st.session_state.board[i] = st.session_state.turn
            st.session_state.turn = 'O' if st.session_state.turn == 'X' else 'X'
            check_winner()

    def reset_game():
        st.session_state.board = [''] * 9
        st.session_state.turn = 'X'
        st.session_state.winner = None
        st.session_state.draw = False

    # Display Board
    cols = st.columns(3)
    for i in range(9):
        with cols[i % 3]:
            # Use a unique key for each button to avoid conflicts
            if st.button(st.session_state.board[i] if st.session_state.board[i] != '' else ' ', key=f"ttt_{i}"):
                handle_click(i)
                st.rerun()

    # Game Status
    if st.session_state.winner:
        st.success(f"🎉 Winner: {st.session_state.winner}!")
        if st.button("Play Again", key="reset_win"):
            reset_game()
            st.rerun()
    elif st.session_state.draw:
        st.warning("Draw!")
        if st.button("Play Again", key="reset_draw"):
            reset_game()
            st.rerun()
    else:
        st.info(f"Turn: {st.session_state.turn}")
        if st.button("Reset Game", key="reset_game"):
            reset_game()
            st.rerun()

def ai_joker():
    st.markdown("### 🃏 AI Mood Lifter")
    
    jokes = [
        "Why don't scientists trust atoms? Because they make up everything!",
        "Why did the scarecrow win an award? Because he was outstanding in his field!",
        "Why don't skeletons fight each other? They don't have the guts.",
        "What do you call a fake noodle? An impasta!",
        "Why did the bicycle fall over? Because it was two-tired!",
        "What do you call cheese that isn't yours? Nacho cheese!",
        "Why couldn't the leopard play hide and seek? Because he was always spotted!",
        "Math is the only place where people buy 64 watermelons and no one wonders why.",
        "I told my wife she was drawing her eyebrows too high. She looked surprised."
    ]
    
    quotes = [
        "Believe you can and you're halfway there.",
        "The only way to do great work is to love what you do.",
        "It always seems impossible until it's done.",
        "Keep your face always toward the sunshine—and shadows will fall behind you.",
        "Happiness is not something ready made. It comes from your own actions."
    ]
    
    if st.button("Tell me a Joke 🤣"):
        st.balloons()
        st.success(random.choice(jokes))
        
    if st.button("Inspire Me 💡"):
        st.info(random.choice(quotes))
