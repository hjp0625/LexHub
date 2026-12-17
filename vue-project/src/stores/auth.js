import { ref, computed } from 'vue';
import { defineStore } from 'pinia';
import { api } from '../services/api';
export const useAuthStore = defineStore('auth', () => {
    const token = ref(localStorage.getItem('access_token') || '');
    const userName = ref(localStorage.getItem('user_name') || '');
    const userEmail = ref(localStorage.getItem('user_email') || '');
    const userPlan = ref(localStorage.getItem('user_plan') || '免费版');
    const isAdmin = ref(localStorage.getItem('user_is_admin') === 'true');
    const isAuthenticated = computed(() => !!token.value);
    const userInfo = computed(() => ({
        name: userName.value,
        email: userEmail.value,
        plan: userPlan.value,
        is_admin: isAdmin.value,
    }));
    function _saveToStorage() {
        localStorage.setItem('access_token', token.value);
        localStorage.setItem('user_name', userName.value);
        localStorage.setItem('user_email', userEmail.value);
        localStorage.setItem('user_plan', userPlan.value);
        localStorage.setItem('user_is_admin', String(isAdmin.value));
    }
    async function login(email, password) {
        const result = await api.login({ email, password });
        token.value = result.access_token;
        userName.value = result.user.name;
        userEmail.value = result.user.email;
        userPlan.value = result.user.plan;
        isAdmin.value = !!result.user.is_admin;
        _saveToStorage();
        return result;
    }
    async function register(name, email, password) {
        const result = await api.register({ name, email, password });
        return result;
    }
    function logout() {
        token.value = '';
        userName.value = '';
        userEmail.value = '';
        userPlan.value = '免费版';
        isAdmin.value = false;
        localStorage.removeItem('access_token');
        localStorage.removeItem('user_name');
        localStorage.removeItem('user_email');
        localStorage.removeItem('user_plan');
        localStorage.removeItem('user_is_admin');
    }
    async function refreshUser() {
        if (!token.value)
            return;
        try {
            const user = await api.getCurrentUser();
            userName.value = user.name;
            userEmail.value = user.email;
            userPlan.value = user.plan;
            isAdmin.value = !!user.is_admin;
            _saveToStorage();
        }
        catch {
            logout();
        }
    }
    function updateUserName(name) {
        userName.value = name;
        localStorage.setItem('user_name', name);
    }
    return {
        token,
        userName,
        userEmail,
        userPlan,
        isAdmin,
        isAuthenticated,
        userInfo,
        login,
        register,
        logout,
        refreshUser,
        updateUserName,
    };
});
